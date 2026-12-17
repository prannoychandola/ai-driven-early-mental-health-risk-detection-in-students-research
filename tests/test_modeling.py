from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate

from examples.synthetic_demo import FEATURES as DEMO_FEATURES
from examples.synthetic_demo import make_demo_frame, make_test_label_schema
from src.feature_schema import FeatureSchemaSelector
from src.inference import load_artifact, predict, validate_features
from src.labels import validate_label_schema
from src.train_model import compare_models, make_models, make_pipeline, prepare_data, train


def synthetic_frame(rows: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(2026)
    target = np.array(["lower", "higher"] * (rows // 2), dtype=object)
    age = rng.integers(18, 27, rows).astype(float)
    age[2] = np.nan
    return pd.DataFrame(
        {
            "age": age,
            "sleep_pattern": np.where(target == "higher", "irregular", "regular"),
            "email_address": [f"person-{i}@example.test" for i in range(rows)],
            "free_text": [f"unique synthetic response {i}" for i in range(rows)],
            "target_copy": target.copy(),
            "class_label": target,
        }
    )


def synthetic_features() -> list[str]:
    return ["age", "sleep_pattern", "email_address", "free_text", "target_copy"]


def synthetic_label_schema() -> dict:
    return {
        "schema_version": 1,
        "target_column": "class_label",
        "intended_construct": "artificial test fixture only",
        "classes": [
            {"value": "lower", "name": "fixture-lower", "definition": "Synthetic test class."},
            {"value": "higher", "name": "fixture-higher", "definition": "Synthetic test class."},
        ],
        "reference_procedure": "Generated deterministically by the unit-test fixture.",
        "approval": {
            "status": "test_only",
            "reference": "unit-test fixture",
            "reviewer": "automated tests",
            "date": "2026-11-28",
        },
    }


class DataValidationTests(unittest.TestCase):
    def test_synthetic_demo_data_and_schema_are_explicitly_test_only(self):
        frame = make_demo_frame()
        self.assertTrue(frame.equals(make_demo_frame()))
        self.assertEqual(len(frame), 121)
        self.assertEqual(frame["demo_label"].nunique(), 2)
        self.assertFalse(
            np.array_equal(
                frame["demo_label"].eq("demo_class_1"),
                frame["engagement_score"].gt(0),
            )
        )
        self.assertEqual(
            int(frame[[*DEMO_FEATURES, "demo_label"]].duplicated().sum()), 1
        )
        self.assertEqual(make_test_label_schema()["approval"]["status"], "test_only")

    def test_identifier_and_target_names_in_common_naming_styles(self):
        for name in ("student_id", "studentId", "Full-Name", "emailAddress", "date_of_birth"):
            self.assertTrue(FeatureSchemaSelector.is_identifier(name), name)
        frame = pd.DataFrame({"age": [18, 19, 20], "predictedRisk": [0, 1, 2], "student_id": [101, 102, 103]})
        selector = FeatureSchemaSelector().fit(frame)
        self.assertEqual(selector.selected_features_, ["age"])

    def test_small_class_counts_skip_untrainable_calibration(self):
        X = pd.DataFrame({"age": [18, 21, 25, 29]})
        y = pd.Series(["a", "a", "b", "b"])
        results, _, _, _ = compare_models(X, y, folds=2)
        self.assertNotIn("support_vector_machine", results)
        self.assertIn("logistic_regression", results)

    def test_requires_explicit_target_and_never_assumes_last_column(self):
        frame = synthetic_frame()
        with self.assertRaisesRegex(ValueError, "explicitly labeled target"):
            prepare_data(frame, "missing", synthetic_features())

    def test_rejects_empty_data_missing_labels_and_single_class(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            prepare_data(pd.DataFrame(), "target", synthetic_features())
        frame = synthetic_frame()
        frame.loc[0, "class_label"] = None
        with self.assertRaisesRegex(ValueError, "missing values"):
            prepare_data(frame, "class_label", synthetic_features())
        frame = synthetic_frame()
        frame["class_label"] = "one-class"
        with self.assertRaisesRegex(ValueError, "at least two"):
            prepare_data(frame, "class_label", synthetic_features())
        with self.assertRaisesRegex(ValueError, "explicit predictor feature schema"):
            prepare_data(synthetic_frame(), "class_label", [])

    def test_rejects_target_as_a_predictor_and_missing_class_support(self):
        frame = synthetic_frame()
        with self.assertRaisesRegex(ValueError, "cannot also be a feature"):
            prepare_data(frame, "class_label", ["class_label"])
        X, y = prepare_data(frame, "class_label", synthetic_features())
        y.iloc[:56] = "lower"
        with self.assertRaisesRegex(ValueError, "rarest class"):
            compare_models(X, y, folds=5)

    def test_deduplicates_profiles_and_rejects_conflicting_duplicate_labels(self):
        frame = synthetic_frame()
        duplicate = frame.iloc[[1]].copy()
        duplicate.loc[:, "email_address"] = "different-id@example.test"
        frame = pd.concat([frame, duplicate], ignore_index=True)
        X, y = prepare_data(frame, "class_label", synthetic_features())
        self.assertEqual(len(X), 60)
        self.assertEqual(X.attrs["duplicate_predictor_rows_removed"], 1)

        conflicting = frame.copy()
        conflicting.loc[len(conflicting) - 1, "class_label"] = "higher" if y.iloc[1] == "lower" else "lower"
        with self.assertRaisesRegex(ValueError, "conflicting target labels"):
            prepare_data(conflicting, "class_label", synthetic_features())

    def test_requires_approved_label_schema_with_exact_classes(self):
        frame = synthetic_frame()
        schema = synthetic_label_schema()
        with self.assertRaisesRegex(ValueError, "human-approved"):
            validate_label_schema(schema, "class_label", frame["class_label"])
        validate_label_schema(schema, "class_label", frame["class_label"], allow_test_schema=True)
        altered = {**schema, "classes": schema["classes"][:1]}
        with self.assertRaisesRegex(ValueError, "at least two"):
            validate_label_schema(altered, "class_label", frame["class_label"], allow_test_schema=True)


class FoldFittedPreprocessingTests(unittest.TestCase):
    def test_selector_drops_identifiers_copied_target_and_free_text(self):
        frame = synthetic_frame()
        X = frame.drop(columns="class_label")
        selector = FeatureSchemaSelector().fit(X, frame["class_label"])
        self.assertNotIn("email_address", selector.selected_features_)
        self.assertNotIn("target_copy", selector.selected_features_)
        self.assertNotIn("free_text", selector.selected_features_)
        self.assertIn("age", selector.selected_features_)
        self.assertIn("sleep_pattern", selector.selected_features_)

    def test_pipeline_imputes_and_ignores_unseen_categories(self):
        frame = synthetic_frame()
        X, y = prepare_data(frame, "class_label", synthetic_features())
        pipeline = make_pipeline(make_models(42)["logistic_regression"])
        pipeline.fit(X, y)
        new_row = X.iloc[[0]].copy()
        new_row.loc[:, "sleep_pattern"] = "new synthetic category"
        new_row.loc[:, "age"] = np.nan
        self.assertIn(pipeline.predict(new_row)[0], {"lower", "higher"})

    def test_cardinality_filter_is_fit_inside_each_training_fold(self):
        frame = synthetic_frame()
        frame["fold_boundary_text"] = [f"group-{i % 11}" for i in range(len(frame))]
        X, y = prepare_data(frame, "class_label", [*synthetic_features(), "fold_boundary_text"])
        full_fit = FeatureSchemaSelector().fit(X, y)
        self.assertIn("fold_boundary_text", full_fit.selected_features_)

        pipeline = make_pipeline(make_models(42)["logistic_regression"])
        cv_results = cross_validate(
            pipeline,
            X,
            y,
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
            scoring="accuracy",
            return_estimator=True,
            error_score="raise",
        )
        for fitted_fold in cv_results["estimator"]:
            self.assertNotIn(
                "fold_boundary_text",
                fitted_fold.named_steps["feature_schema"].selected_features_,
            )


class ArtifactAndInferenceTests(unittest.TestCase):
    def test_calibrated_svm_wraps_fold_fitted_preprocessing(self):
        X, y = prepare_data(synthetic_frame(), "class_label", synthetic_features())
        calibrated = make_pipeline(make_models(42)["support_vector_machine"])
        self.assertIn("feature_schema", calibrated.estimator.named_steps)
        self.assertIn("preprocessing", calibrated.estimator.named_steps)
        fitted = calibrated.fit(X, y)
        self.assertEqual(len(fitted.calibrated_classifiers_), 1)
        self.assertTrue(np.isfinite(fitted.predict_proba(X)).all())

    def test_cross_validation_reports_metrics_and_persists_full_pipeline(self):
        frame = synthetic_frame()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifact_path = root / "model.joblib"
            report_path = root / "report.json"
            report = train(
                frame, "class_label", synthetic_label_schema(), artifact_path, report_path,
                feature_columns=synthetic_features(), folds=3, random_state=17, allow_test_schema=True,
            )
            self.assertEqual(report["data_provenance"], "synthetic_test_only")
            self.assertEqual(set(report["models"]), set(make_models(17)))
            for metrics in report["models"].values():
                for metric in ("accuracy", "precision_weighted", "recall_weighted", "f1_weighted", "roc_auc_ovr_weighted"):
                    self.assertEqual(len(metrics[metric]["folds"]), 3)
                    self.assertTrue(np.isfinite(metrics[metric]["mean"]))
                    self.assertTrue(np.isfinite(metrics[metric]["std"]))
            self.assertTrue(artifact_path.is_file())
            self.assertEqual(json.loads(report_path.read_text(encoding="utf-8"))["selected_model"], report["selected_model"])
            with self.assertRaisesRegex(ValueError, "test-only model artifact"):
                load_artifact(artifact_path)
            artifact = load_artifact(artifact_path, allow_test_only=True)
            result = predict(artifact, {"age": 21, "sleep_pattern": "unseen synthetic category"})
            self.assertIn(result["prediction"], {"lower", "higher"})
            self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0)
            direct = artifact["pipeline"].predict(
                pd.DataFrame([{**{column: np.nan for column in artifact["feature_columns"]}, "age": 21, "sleep_pattern": "unseen synthetic category"}])
            )[0]
            self.assertEqual(result["prediction"], str(direct))
            self.assertEqual(artifact["feature_columns"], ["age", "sleep_pattern"])

    def test_bad_artifacts_extra_fields_and_invalid_dimensions_fail_cleanly(self):
        with self.assertRaises(FileNotFoundError):
            load_artifact("does-not-exist.joblib")
        frame = synthetic_frame()
        X, y = prepare_data(frame, "class_label", synthetic_features())
        pipeline = make_pipeline(make_models(42)["logistic_regression"]).fit(X, y)
        artifact = {
            "artifact_version": 1,
            "pipeline": pipeline,
            "model_name": "logistic_regression",
            "feature_columns": list(X.columns),
            "numeric_features": list(X.select_dtypes(include=np.number).columns),
            "classes": ["higher", "lower"],
        }
        with self.assertRaisesRegex(ValueError, "Unexpected feature"):
            validate_features(artifact, {"age": 20, "surprise": 1})
        with self.assertRaisesRegex(ValueError, "finite number"):
            validate_features(artifact, {"age": "twenty", "sleep_pattern": "regular"})
        with self.assertRaisesRegex(ValueError, "scalar"):
            validate_features(artifact, {"age": [20]})


if __name__ == "__main__":
    unittest.main()
