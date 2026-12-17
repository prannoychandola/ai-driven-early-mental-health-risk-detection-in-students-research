import importlib.util
import math
import unittest


@unittest.skipUnless(importlib.util.find_spec("imblearn"), "Install optional experimental dependencies.")
class ImbalanceTests(unittest.TestCase):
    def test_synthetic_only_fold_resampling_and_holdout(self):
        from examples.imbalance_benchmark import run
        report = run()
        self.assertIn("SYNTHETIC", report["notice"])
        self.assertEqual(report["input_shape"], [600, 12])
        self.assertEqual(report["holdout_shape"], [150, 12])
        self.assertEqual(report["dev_shape"], [450, 12])
        for fold in report["fold_counts"]:
            self.assertEqual(sum(fold["train"].values()), 360)
            self.assertEqual(sum(fold["validation"].values()), 90)
        for model in ("smote","adasyn","random_oversampling"):
            self.assertTrue(all(any(value > 0 for value in fold.values())
                                for fold in report["dev_metrics"][model]["requested_sampling_by_fold"]))
        self.assertTrue(all(math.isfinite(metric) for metric in report["holdout_selected_only"].values()))
        self.assertEqual(report["selected"], max(report["dev_metrics"],
            key=lambda name: (report["dev_metrics"][name]["average_precision"]["mean"], name)))
