import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("imblearn"), "Optional benchmark dependencies.")
class CalibrationRobustnessTests(unittest.TestCase):
    def test_reliability_bounds_and_bin_accounting(self):
        from examples.calibration_robustness import calibration_metrics
        y = np.array([0, 0, 1, 1])
        p = np.array([0.0, 0.25, 0.75, 1.0])
        report = calibration_metrics(y, p)
        self.assertAlmostEqual(report["brier"], 0.03125)
        self.assertAlmostEqual(report["ece"], 0.125)
        self.assertEqual(sum(row["count"] for row in report["reliability_bins"]), 4)
        self.assertEqual(report["reliability_bins"][-1]["count"], 1)
        with self.assertRaises(ValueError):
            calibration_metrics(y, [0.0, 0.5, np.nan, 1.0])

    def test_finite_sample_conformal_quantile_and_set_metrics(self):
        from examples.calibration_robustness import (conformal_quantile, fit_conformal,
                                                     prediction_sets, set_metrics)
        self.assertEqual(conformal_quantile([0.1, 0.2], 0.1), 1.0)
        self.assertAlmostEqual(conformal_quantile(np.arange(9)/10, 0.2), 0.7)
        thresholds = fit_conformal([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        self.assertEqual(thresholds["class_conditional_quantiles"], {"0": 1.0, "1": 1.0})
        sets = prediction_sets([0.1, 0.5, 0.9], [0.3, 0.3])
        np.testing.assert_array_equal(sets, [[True, False], [False, False], [False, True]])
        result = set_metrics([0, 1, 1], sets)
        self.assertAlmostEqual(result["coverage"], 2/3)
        self.assertAlmostEqual(result["empty_fraction"], 1/3)
        self.assertEqual(result["singleton_accuracy"], 1.0)

    def test_shift_preserves_clean_and_seed_determinism(self):
        from examples.calibration_robustness import new_stress_cases
        X = np.arange(24.0).reshape(6, 4)
        y = new_stress_cases(X, X[:4], seed=5)
        z = new_stress_cases(X, X[:4], seed=5)
        np.testing.assert_array_equal(y["clean"], X)
        np.testing.assert_array_equal(y["noise_0_5sd"], z["noise_0_5sd"])
        np.testing.assert_array_equal(y["first_two_shift_0_5sd"][:, 2:], X[:, 2:])
        self.assertFalse(np.array_equal(y["first_two_shift_0_5sd"][:, :2], X[:, :2]))

    def test_end_to_end_partition_and_model_selection(self):
        from examples.calibration_robustness import run, CALIBRATION_METHODS
        report = run(seed=606)
        self.assertEqual([sum(report["partition_counts"][name].values())
                          for name in ("development", "conformal", "holdout")], [360, 90, 150])
        scores = report["development_base_ap"]
        self.assertEqual(report["selected_base"], max(scores, key=lambda name: (scores[name], name)))
        calibration = report["development_calibration"]
        self.assertEqual(report["selected_calibration"], min(
            CALIBRATION_METHODS, key=lambda name: (calibration[name]["log_loss"],
                                                   CALIBRATION_METHODS.index(name))))
        for scenario in report["holdout_scenarios"].values():
            for name in ("marginal_sets", "class_conditional_sets"):
                metrics = scenario[name]
                self.assertAlmostEqual(metrics["empty_fraction"] + metrics["singleton_fraction"]
                                       + metrics["both_fraction"], 1.0)
                self.assertTrue(0.0 <= metrics["coverage"] <= 1.0)
            self.assertEqual(sum(scenario["selected_tuned_operating_point"]["confusion_matrix"].values()), 150)

    def test_checked_in_report_summary_matches_runs(self):
        import json
        from pathlib import Path
        root = Path(__file__).resolve().parents[1] / "benchmarks/calibration-robustness"
        summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
        runs = [json.loads((root / name).read_text(encoding="utf-8")) for name in summary["run_files"]]
        self.assertEqual([run["seed"] for run in runs], summary["design"]["seeds"])
        for case in ("clean", "noise_0_5sd", "first_two_shift_0_5sd"):
            for section in ("raw_probability_metrics", "selected_probability_metrics",
                            "raw_tuned_operating_point", "selected_tuned_operating_point"):
                for metric, stats in summary["summary"][case][section].items():
                    values = [run["holdout_scenarios"][case][section][metric] for run in runs]
                    self.assertAlmostEqual(stats["mean"], float(np.mean(values)))
                    self.assertAlmostEqual(stats["std"], float(np.std(values)))
