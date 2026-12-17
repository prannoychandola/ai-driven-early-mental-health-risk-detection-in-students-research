"""Synthetic numeric experiment: fold-local resampling and an untouched holdout."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
import imblearn
from imblearn.over_sampling import ADASYN, RandomOverSampler, SMOTE
from imblearn.pipeline import Pipeline
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.preprocessing import StandardScaler


def counts(y) -> dict[str, int]:
    return {str(label): int(count) for label, count in sorted(Counter(y).items())}


def make_candidates(seed: int) -> dict:
    def pipeline(sampler, balanced=False):
        return Pipeline([
            ("scaler", StandardScaler()),
            ("sampler", sampler),
            ("model", LogisticRegression(max_iter=2000, random_state=seed,
                                         class_weight="balanced" if balanced else None)),
        ])
    return {
        "unweighted": pipeline("passthrough"),
        "class_weight": pipeline("passthrough", balanced=True),
        "random_oversampling": pipeline(RandomOverSampler(random_state=seed)),
        "smote": pipeline(SMOTE(random_state=seed, k_neighbors=5)),
        "adasyn": pipeline(ADASYN(random_state=seed, n_neighbors=5)),
    }


def run(seed: int = 42) -> dict:
    X, y = make_classification(n_samples=600, n_features=12, n_informative=6,
                               n_redundant=2, n_clusters_per_class=2, weights=[0.9, 0.1],
                               class_sep=0.85, flip_y=0.02, random_state=seed)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    candidates = make_candidates(seed)
    scores = {}
    fold_counts = [{"train": counts(y_dev[train]), "validation": counts(y_dev[valid])}
                   for train, valid in cv.split(X_dev, y_dev)]
    for name, pipeline in candidates.items():
        result = cross_validate(pipeline, X_dev, y_dev, cv=cv,
                                scoring={"average_precision":"average_precision", "f1":"f1",
                                         "precision":"precision", "recall":"recall"},
                                return_estimator=True, error_score="raise")
        scores[name] = {
            metric: {"mean": float(np.mean(result["test_" + metric])),
                     "std": float(np.std(result["test_" + metric], ddof=0)),
                     "folds": result["test_" + metric].tolist()}
            for metric in ("average_precision","f1","precision","recall")
        }
        # The sampler is a fitted pipeline step in each inner training split.
        scores[name]["requested_sampling_by_fold"] = [
            {str(label): int(count) for label, count in
             getattr(estimator.named_steps["sampler"], "sampling_strategy_", {}).items()}
            for estimator in result["estimator"]
        ]
    selected = max(scores, key=lambda name: (scores[name]["average_precision"]["mean"], name))
    model = candidates[selected].fit(X_dev, y_dev)
    probability = model.predict_proba(X_test)[:, 1]
    predicted = model.predict(X_test)
    return {
        "notice":"SYNTHETIC NUMERIC SOFTWARE EXPERIMENT ONLY; not student data or clinical evidence.",
        "versions":{"numpy":np.__version__,"sklearn":sklearn.__version__,"imblearn":imblearn.__version__},
        "seed":seed, "input_shape":list(X.shape), "dev_shape":list(X_dev.shape),
        "holdout_shape":list(X_test.shape), "original_counts":counts(y),
        "dev_counts":counts(y_dev), "holdout_counts":counts(y_test), "fold_counts":fold_counts,
        "dev_metrics":scores, "selection_rule":"highest mean development average precision, name breaks ties",
        "selected":selected,
        "holdout_selected_only":{
            "average_precision":float(average_precision_score(y_test, probability)),
            "f1":float(f1_score(y_test,predicted,zero_division=0)),
            "precision":float(precision_score(y_test,predicted,zero_division=0)),
            "recall":float(recall_score(y_test,predicted,zero_division=0)),
        },
        "caveat":"The holdout is evaluated only after model selection. Average precision is a precision-recall summary, not trapezoidal PR-AUC. SMOTE/ADASYN are applied only to numeric synthetic training features; this does not justify augmentation of mixed survey data.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(run(args.seed), indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)


if __name__ == "__main__":
    main()
