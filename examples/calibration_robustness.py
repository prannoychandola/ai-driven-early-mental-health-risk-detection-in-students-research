"""Synthetic-only calibration, conformal prediction-set and feature-shift audit."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import imblearn
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import make_classification
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from examples.imbalance_benchmark import counts
from examples.threshold_benchmark import candidates, metrics, select_threshold

SEEDS = (606, 707, 808, 909, 1010)
CALIBRATION_METHODS = ("raw", "sigmoid", "isotonic")
ALPHA = 0.1
THRESHOLD_GRID = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def probabilities(y, p):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if (y.ndim != 1 or p.shape != y.shape or not len(y) or
            not set(np.unique(y)).issubset({0, 1}) or not np.isfinite(p).all()
            or np.any(p < 0) or np.any(p > 1)):
        raise ValueError("Expected aligned binary labels and finite probabilities in [0, 1].")
    return y, p


def calibration_metrics(y, p, bins=10):
    """Proper scoring rules and descriptive fixed-width reliability bins."""
    y, p = probabilities(y, p)
    if bins < 2 or len(np.unique(y)) != 2:
        raise ValueError("Calibration audit requires both binary classes and at least two bins.")
    bucket = np.minimum((p * bins).astype(int), bins - 1)
    rows, ece = [], 0.0
    for i in range(bins):
        selected = bucket == i
        n = int(selected.sum())
        predicted = float(p[selected].mean()) if n else None
        observed = float(y[selected].mean()) if n else None
        if n:
            ece += n / len(y) * abs(predicted - observed)
        rows.append({"lower": i / bins, "upper": (i + 1) / bins, "count": n,
                     "mean_probability": predicted, "positive_fraction": observed})
    return {"brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p, labels=[0, 1])),
            "ece": float(ece), "average_precision": float(average_precision_score(y, p)),
            "roc_auc": float(roc_auc_score(y, p)), "reliability_bins": rows}


def conformal_quantile(scores, alpha=ALPHA):
    """Finite-sample corrected split-conformal order statistic for scores in [0,1]."""
    scores = np.asarray(scores, dtype=float)
    if (scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all()
            or np.any(scores < 0) or np.any(scores > 1) or not 0 < alpha < 1):
        raise ValueError("Invalid conformal scores or alpha.")
    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    # The conservative all-label fallback equals +infinity on bounded scores.
    return float(np.partition(scores, rank - 1)[rank - 1]) if rank <= len(scores) else 1.0


def fit_conformal(y_cal, p_cal, alpha=ALPHA):
    y_cal, p_cal = probabilities(y_cal, p_cal)
    if set(np.unique(y_cal)) != {0, 1}:
        raise ValueError("Calibration partition must contain both classes.")
    true_scores = np.where(y_cal == 1, 1 - p_cal, p_cal)
    return {"alpha": alpha, "marginal_quantile": conformal_quantile(true_scores, alpha),
            "class_conditional_quantiles": {str(label): conformal_quantile(
                true_scores[y_cal == label], alpha) for label in (0, 1)},
            "calibration_counts": counts(y_cal)}


def prediction_sets(p, quantiles):
    p = np.asarray(p, dtype=float)
    q = np.asarray(quantiles, dtype=float)
    if (p.ndim != 1 or not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1)
            or q.shape != (2,) or not np.isfinite(q).all() or np.any(q < 0) or np.any(q > 1)):
        raise ValueError("Invalid probabilities or class quantiles.")
    # Columns correspond to labels 0 and 1; do not force a singleton.
    return np.column_stack((p <= q[0], 1 - p <= q[1]))


def set_metrics(y, sets):
    y, sets = np.asarray(y), np.asarray(sets, dtype=bool)
    if (y.ndim != 1 or not len(y) or not set(np.unique(y)).issubset({0, 1})
            or sets.shape != (len(y), 2)):
        raise ValueError("Expected binary labels and a two-column prediction-set indicator.")
    covered = sets[np.arange(len(y)), y.astype(int)]
    size = sets.sum(axis=1)
    singleton = size == 1
    return {"coverage": float(covered.mean()), "per_class_coverage": {
                str(label): float(covered[y == label].mean()) if np.any(y == label) else None
                for label in (0, 1)},
            "mean_set_size": float(size.mean()), "empty_fraction": float((size == 0).mean()),
            "singleton_fraction": float(singleton.mean()), "both_fraction": float((size == 2).mean()),
            "singleton_accuracy": float(covered[singleton].mean()) if singleton.any() else None}


def calibrated_estimator(base, method, seed):
    if method == "raw":
        return clone(base)
    if method not in CALIBRATION_METHODS:
        raise ValueError("Unknown calibration method.")
    # A fresh inner CV wraps the full estimator, including any scaler/sampler.
    return CalibratedClassifierCV(
        estimator=clone(base), method=method, ensemble=False,
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=seed))


def new_stress_cases(X_test, X_dev, seed):
    scale = X_dev.std(axis=0)
    rng = np.random.default_rng(seed)
    shifted = X_test.copy()
    shifted[:, :2] += 0.5 * scale[:2]
    return {"clean": X_test, "noise_0_5sd": X_test + rng.normal(size=X_test.shape) * 0.5 * scale,
            "first_two_shift_0_5sd": shifted}


def run(seed):
    X, y = make_classification(n_samples=600, n_features=12, n_informative=6,
                               n_redundant=2, weights=[0.9, 0.1],
                               n_clusters_per_class=2, class_sep=0.85,
                               flip_y=0.02, random_state=seed)
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed)
    X_dev, X_cal, y_dev, y_cal = train_test_split(
        X_rest, y_rest, test_size=0.2, stratify=y_rest, random_state=seed + 1)
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(X_dev, y_dev))
    _, pool = candidates(seed)
    model_scores, raw_oof = {}, {}
    for name, estimator in pool.items():
        p = cross_val_predict(estimator, X_dev, y_dev, cv=folds, method="predict_proba")[:, 1]
        raw_oof[name] = p
        model_scores[name] = float(np.mean([average_precision_score(y_dev[v], p[v]) for _, v in folds]))
    chosen = max(model_scores, key=lambda name: (model_scores[name], name))
    base = pool[chosen]
    out_of_fold = {"raw": raw_oof[chosen]}
    for method in CALIBRATION_METHODS[1:]:
        out_of_fold[method] = cross_val_predict(
            calibrated_estimator(base, method, seed), X_dev, y_dev, cv=folds,
            method="predict_proba")[:, 1]
    dev_calibration = {method: calibration_metrics(y_dev, p) for method, p in out_of_fold.items()}
    selected = min(CALIBRATION_METHODS, key=lambda name: (
        dev_calibration[name]["log_loss"], CALIBRATION_METHODS.index(name)))
    threshold = select_threshold(y_dev, out_of_fold[selected])
    raw_threshold = select_threshold(y_dev, out_of_fold["raw"])
    raw = calibrated_estimator(base, "raw", seed).fit(X_dev, y_dev)
    final = raw if selected == "raw" else calibrated_estimator(base, selected, seed).fit(X_dev, y_dev)
    # Only now access the RESERVED conformal calibration labels.
    conformal = fit_conformal(y_cal, final.predict_proba(X_cal)[:, 1])
    mq = conformal["marginal_quantile"]
    cq = [conformal["class_conditional_quantiles"][str(label)] for label in (0, 1)]
    scenarios = {}
    for name, features in new_stress_cases(X_test, X_dev, seed).items():
        p_raw, p = raw.predict_proba(features)[:, 1], final.predict_proba(features)[:, 1]
        scenarios[name] = {
            "raw_probability_metrics": calibration_metrics(y_test, p_raw),
            "selected_probability_metrics": calibration_metrics(y_test, p),
            "raw_tuned_operating_point": metrics(y_test, p_raw, raw_threshold),
            "selected_tuned_operating_point": metrics(y_test, p, threshold),
            "marginal_sets": set_metrics(y_test, prediction_sets(p, [mq, mq])),
            "class_conditional_sets": set_metrics(y_test, prediction_sets(p, cq)),
            "fixed_threshold_sensitivity": [
                {"threshold": t, "precision": point["precision"], "recall": point["recall"],
                 "f2": point["f2"], "false_positives": point["confusion_matrix"]["fp"],
                 "false_negatives": point["confusion_matrix"]["fn"]}
                for t in THRESHOLD_GRID for point in [metrics(y_test, p, t)]],
        }
    return {"seed": seed, "partition_counts": {"development": counts(y_dev), "conformal": counts(y_cal),
                                               "holdout": counts(y_test)},
            "development_base_ap": model_scores, "selected_base": chosen,
            "development_calibration": dev_calibration, "selected_calibration": selected,
            "raw_threshold": raw_threshold, "selected_threshold": threshold,
            "conformal": conformal, "holdout_scenarios": scenarios}


def study(seeds=SEEDS):
    results = [run(seed) for seed in seeds]
    summary = {}
    for case in results[0]["holdout_scenarios"]:
        rows = [row["holdout_scenarios"][case] for row in results]
        summary[case] = {}
        def summarize(values):
            return {"mean": float(np.mean(values)), "std": float(np.std(values))}
        for section, fields in(
                ("raw_probability_metrics", ("brier", "log_loss", "ece", "average_precision", "roc_auc")),
                ("selected_probability_metrics", ("brier", "log_loss", "ece", "average_precision", "roc_auc")),
                ("raw_tuned_operating_point", ("precision", "recall", "f2")),
                ("selected_tuned_operating_point", ("precision", "recall", "f2")),
                ("marginal_sets", ("coverage", "mean_set_size", "singleton_fraction", "both_fraction")),
                ("class_conditional_sets", ("coverage", "mean_set_size", "singleton_fraction", "both_fraction"))):
            summary[case][section] = {field: summarize([r[section][field] for r in rows]) for field in fields}
            if section.endswith("_sets"):
                summary[case][section]["positive_coverage"] = summarize(
                    [r[section]["per_class_coverage"]["1"] for r in rows])
    return {"notice": "SYNTHETIC SOFTWARE EXPERIMENT ONLY; not student data or clinical evidence.",
            "versions": {"numpy": np.__version__, "scikit_learn": sklearn.__version__,
                         "imbalanced_learn": imblearn.__version__},
            "design": {"seeds": list(seeds), "partition_sizes": [360, 90, 150],
                       "base_selection": "Development mean fold AP, 5 stratified folds.",
                       "calibration_selection": "Minimum development OOF log loss; calibration fitted inside each outer fold via 3-fold inner CV.",
                       "threshold_selection": "Development OOF F2; NOT holdout threshold sweep.",
                       "prediction_sets": "Separate 90-example conformal calibration partition; finite-sample corrected order statistic.",
                       "alpha": ALPHA, "stress": "Fixed perturbations using development feature SD; no refitting or retuning.",
                       "limitations": "Descriptive synthetic results, small class counts, calibration ECE bin sensitivity, exchangeability not established under shift; coverage is not a clinical guarantee."},
            "runs": results, "summary": summary}


def write_report(result, output_dir):
    """Write a compact manifest plus independently inspectable per-seed JSON files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {name: value for name, value in result.items() if name != "runs"}
    summary["run_files"] = []
    for run_result in result["runs"]:
        filename = f"seed-{run_result['seed']}.json"
        (output_dir / filename).write_text(json.dumps(run_result, indent=2) + "\n", encoding="utf-8")
        summary["run_files"].append(filename)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    write_report(study(), args.output_dir)


if __name__ == "__main__":
    main()
