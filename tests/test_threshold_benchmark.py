import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("imblearn"), "Optional benchmark dependencies.")
class ThresholdBenchmarkTests(unittest.TestCase):
    def test_threshold_optimizes_f2_on_development_only(self):
        from examples.threshold_benchmark import metrics, select_threshold
        labels = np.array([0, 0, 1, 1, 0, 1])
        probability = np.array([0.04, 0.1, 0.3, 0.4, 0.2, 0.45])
        threshold = select_threshold(labels, probability)
        self.assertAlmostEqual(threshold, 0.3)
        self.assertEqual(metrics(labels, probability, threshold)["f2"], 1)
        with self.assertRaises(ValueError):
            select_threshold(labels, probability[:-1])

    def test_paired_bootstrap_identity(self):
        from examples.threshold_benchmark import paired_bootstrap
        y = np.array([0, 0, 0, 1, 1])
        p = np.array([0.1, 0.7, 0.3, 0.5, 0.9])
        intervals = paired_bootstrap(y, p, p, 0.5, seed=1, replicates=10)
        self.assertTrue(all(interval == [0.0, 0.0] for interval in intervals.values()))

    def test_end_to_end_model_selection_and_holdout_accounting(self):
        from examples.threshold_benchmark import run
        report = run(seed=101, replicates=10)
        self.assertEqual(sum(report["development_counts"].values()), 450)
        self.assertEqual(sum(report["holdout_counts"].values()), 150)
        development = report["development_candidates"]
        selected = max(development, key=lambda name: (
            development[name]["mean_fold_average_precision"], name))
        self.assertEqual(selected, report["expanded_strategy_selected"])
        self.assertTrue(0 <= report["selected_threshold"] <= 1)
        self.assertEqual(report["holdout_expanded_default"]["average_precision"],
                         report["holdout_expanded_tuned"]["average_precision"])
        for name in ("holdout_original_default", "holdout_expanded_default", "holdout_expanded_tuned"):
            self.assertEqual(sum(report[name]["confusion_matrix"].values()), 150)
