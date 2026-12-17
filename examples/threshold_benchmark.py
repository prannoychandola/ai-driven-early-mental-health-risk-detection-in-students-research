"""Synthetic-only benchmark: development model/threshold selection and holdout audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import imblearn
import numpy as np
import sklearn
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             fbeta_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from examples.imbalance_benchmark import counts, make_candidates

SEEDS = (42, 101, 202, 303, 404, 505)
BOOTSTRAP_REPLICATES = 500


def candidates(seed):
    original = make_candidates(seed)
    expanded = {
        **original,
        "random_forest": RandomForestClassifier(n_estimators=160, min_samples_leaf=4,
                                                 random_state=seed, n_jobs=1),
        "weighted_random_forest": RandomForestClassifier(n_estimators=160, min_samples_leaf=4,
                                                          class_weight="balanced",
                                                          random_state=seed, n_jobs=1),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=100,
                                                                 max_leaf_nodes=15,
                                                                 l2_regularization=1.0,
                                                                 random_state=seed),
    }
    return original, expanded


def select_threshold(y_dev, probability):
    """Select an F2 operating point using out-of-fold development predictions."""
    y_dev, probability = np.asarray(y_dev), np.asarray(probability)
    if (y_dev.ndim != 1 or probability.shape != y_dev.shape
            or set(np.unique(y_dev)) != {0, 1} or not np.isfinite(probability).all()
            or np.any(probability < 0) or np.any(probability > 1)):
        raise ValueError("Require binary labels and aligned finite probabilities in [0, 1].")
    p, r, thresholds = precision_recall_curve(y_dev, probability)
    numerator = 5 * p[:-1] * r[:-1]
    denominator = 4 * p[:-1] + r[:-1]
    f2 = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    # Deterministic tie break: prefer the higher threshold (fewer false positives).
    best = max(range(len(thresholds)), key=lambda i: (f2[i], thresholds[i]))
    return float(thresholds[best])


def metrics(y, probability, threshold):
    prediction = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "average_precision": float(average_precision_score(y, probability)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "f2": float(fbeta_score(y, prediction, beta=2, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def paired_bootstrap(y, old_probability, new_probability, threshold, seed, replicates):
    """Stratified paired percentile intervals conditional on these fitted models."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    classes = [np.flatnonzero(y == label) for label in (0, 1)]
    values = {key: [] for key in ("average_precision", "precision", "recall", "f2")}
    # Metrics are computed directly to avoid repeated validation overhead.
    def prf(y_i, predicted):
        tp = np.sum((y_i == 1) & predicted)
        fp = np.sum((y_i == 0) & predicted)
        fn = np.sum((y_i == 1) & ~predicted)
        return np.array([tp / max(tp+fp, 1), tp / max(tp+fn, 1),
                         5*tp / max(5*tp+4*fn+fp, 1)])
    for _ in range(replicates):
        indices = np.concatenate([rng.choice(group, size=len(group), replace=True) for group in classes])
        y_i = y[indices]
        old, new = old_probability[indices], new_probability[indices]
        values["average_precision"].append(average_precision_score(y_i, new) -
                                            average_precision_score(y_i, old))
        diffs = prf(y_i, new >= threshold) - prf(y_i, old >= 0.5)
        for key, value in zip(("precision", "recall", "f2"), diffs):
            values[key].append(float(value))
    return {key: np.percentile(value, [2.5, 97.5]).tolist() for key, value in values.items()}


def run(seed, replicates=BOOTSTRAP_REPLICATES):
    X, y = make_classification(n_samples=600, n_features=12, n_informative=6,
                               n_redundant=2, n_clusters_per_class=2, weights=[0.9, 0.1],
                               class_sep=0.85, flip_y=0.02, random_state=seed)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.25,
                                                   stratify=y, random_state=seed)
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(X_dev, y_dev))
    original, expanded = candidates(seed)
    dev = {}
    oof = {}
    for name, model in expanded.items():
        p = cross_val_predict(model, X_dev, y_dev, cv=folds, method="predict_proba")[:, 1]
        oof[name] = p
        scores = [average_precision_score(y_dev[valid], p[valid]) for _, valid in folds]
        dev[name] = {"mean_fold_average_precision": float(np.mean(scores)),
                     "std_fold_average_precision": float(np.std(scores)),
                     "fold_average_precision": scores}
    # Neither the model nor its operating point depends on the holdout.
    def key(name):
        return dev[name]["mean_fold_average_precision"], name
    baseline = max(original, key=key)
    selected = max(expanded, key=key)
    threshold = select_threshold(y_dev, oof[selected])
    baseline_model = expanded[baseline].fit(X_dev, y_dev)
    p_old = baseline_model.predict_proba(X_test)[:, 1]
    p_new = p_old if selected == baseline else expanded[selected].fit(X_dev, y_dev).predict_proba(X_test)[:, 1]
    return {
        "seed": seed, "development_counts": counts(y_dev), "holdout_counts": counts(y_test),
        "development_candidates": dev, "original_strategy_selected": baseline,
        "expanded_strategy_selected": selected, "selected_threshold": threshold,
        "development_oof_at_threshold": metrics(y_dev, oof[selected], threshold),
        "holdout_original_default": metrics(y_test, p_old, 0.5),
        "holdout_expanded_default": metrics(y_test, p_new, 0.5),
        "holdout_expanded_tuned": metrics(y_test, p_new, threshold),
        "paired_bootstrap_95pct_difference_tuned_minus_original": paired_bootstrap(
            y_test, p_old, p_new, threshold, seed, replicates),
    }


def study(seeds=SEEDS, replicates=BOOTSTRAP_REPLICATES):
    results = [run(seed, replicates) for seed in seeds]
    fresh = [row for row in results if row["seed"] != 42]
    summaries = {}
    for name in ("holdout_original_default", "holdout_expanded_default", "holdout_expanded_tuned"):
        if fresh:
            summaries[name] = {metric: {
                "mean": float(np.mean([row[name][metric] for row in fresh])),
                "std": float(np.std([row[name][metric] for row in fresh]))}
                for metric in ("average_precision", "precision", "recall", "f1", "f2", "roc_auc")}
    return {
        "notice": "SYNTHETIC NUMERIC BENCHMARK ONLY. Not student or clinical data.",
        "versions": {"numpy": np.__version__, "scikit_learn": sklearn.__version__,
                     "imbalanced_learn": imblearn.__version__},
        "design": {"samples_per_seed": 600, "features": 12, "holdout_fraction": 0.25,
                   "development_folds": 5, "seeds": list(seeds),
                   "model_selection": "Highest mean development fold average precision; name breaks ties.",
                   "threshold_selection": "Highest development pooled out-of-fold F2; higher threshold breaks ties.",
                   "bootstrap_replicates": replicates,
                   "bootstrap_interpretation": "Paired stratified conditional holdout percentile intervals, not population CIs.",
                   "seed_42": "Previously benchmarked illustration, not a fresh confirmation; excluded from aggregate.",
                   "limitations": "Artificial numeric data, small positive holdouts; F2 choice is illustrative not a clinical utility rule."},
        "runs": results, "new_seed_descriptive_summary": summaries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = study()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
