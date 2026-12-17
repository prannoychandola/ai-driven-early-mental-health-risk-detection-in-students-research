# Student Survey ML — Leakage-Aware Research Engineering

[![Tests](https://github.com/prannoychandola/ai-driven-early-mental-health-risk-detection-in-students-research/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/prannoychandola/ai-driven-early-mental-health-risk-detection-in-students-research/actions/workflows/tests.yml)

A Python research-engineering pipeline for explicit label contracts, leakage-aware model evaluation, model artifact management, validated FastAPI inference, and reproducible synthetic experiments on imbalance, thresholds, calibration and uncertainty.

**Research status:** no human-approved mental-health risk target is available. This repository does not contain a validated clinical screening model, and no real-student accuracy or clinical performance metrics are claimed. Earlier numbers and figures based on an invalid target were removed from the current project.

## Project at a glance

| Layer | Implemented engineering |
| --- | --- |
| Data contract | Explicit approved label schema and feature allowlist; identifier and outcome-copy safeguards |
| Modeling | Stratified CV with fold-fitted preprocessing; baseline comparisons and nested SVM calibration |
| Inference | FastAPI JSON validation, trusted Joblib bundles, bounded request size/concurrency, aggregate metrics |
| Release lifecycle | Local SHA-256 artifact checks, atomic activation pointer, version selection and rollback drill |
| Evaluation lab | Synthetic imbalance, development-only threshold selection, independent conformal partition and stress tests |
| Validation | pytest, Ruff, locked dependencies and Docker smoke tests through GitHub Actions |

[Labeling guidelines](LABELING_GUIDELINES.md) · [Engineering walkthrough](docs/INTERVIEW_GUIDE.md) · [Synthetic benchmark reports](benchmarks/) · [Automated checks](https://github.com/prannoychandola/ai-driven-early-mental-health-risk-detection-in-students-research/actions)

### Measured synthetic experiments — not real student data

| Study | Result under the documented synthetic protocol |
| --- | --- |
| [Imbalance](benchmarks/synthetic-imbalance-seed42.json) | Selected unweighted baseline; held-out AP 0.5748 (one seed) |
| [Threshold selection](benchmarks/synthetic-threshold-study.json) | Mean recall 0.3708 → 0.6725 and F2 0.4067 → 0.5677; precision fell from 0.7816 to 0.3924 across five new seeds |
| [Calibration](benchmarks/calibration-robustness/summary.json) | Mean clean holdout log loss 0.2505 → 0.2426; not every metric improved |
| [Prediction sets](benchmarks/calibration-robustness/summary.json) | Class-conditional synthetic positive-class coverage 85.92% versus marginal 34.42%, with many more two-label sets |

The studies use artificial numeric data and disjoint synthetic validation partitions. They demonstrate evaluation design and trade-offs, not effectiveness on actual students. Detailed protocols and reproduction commands are below.

The survey workbook that was previously tracked here contained sensitive responses and identifying fields. It has been removed from the current repository and rewritten Git history. The `data/` directory is ignored to reduce the risk of accidentally re-adding private survey data. The training and test fixtures use artificial data only.

Legacy feature-importance, confusion-matrix, and predicted-risk figures were removed from the current branch because no approved target or reviewed labels support them as project results; their earlier versions remain in Git history.

## Current status

- ✅ Explicit target selection and a required approved label-schema file; no target is inferred from column position.
- ✅ Reviewed predictor columns are required explicitly; exact duplicate predictor profiles are removed before CV, and conflicting labels stop training.
- ✅ Fold-fitted preprocessing and schema checks inside each cross-validation pipeline.
- ✅ Baseline and model comparison code, model artifact persistence, and an inference API.
- ✅ Tests use artificial examples only.
- ⛔ A validated target, class definitions, and approved labels are not present; genuine project results are therefore unavailable.
- ⛔ Do not deploy this as a mental-health screening service. A model trained on unvalidated labels would be misleading and potentially harmful.

## Architecture

```text
Approved labeled table
       │
       ├── Explicit target and reviewed feature allowlist
       │
       ▼
Stratified CV ── each fold fits its own schema filtering, imputers,
       │          one-hot encoder, scaler, and estimator
       ▼
Compare dummy, logistic regression, decision tree, random forest,
SVM, and gradient boosting
       │
       ├── CV means and standard deviations, ROC-AUC, per-class report,
       │   confusion matrix, selection caveat
       ▼
Refit selected pipeline → trusted Joblib artifact → FastAPI inference
```

Identifier fields and suspicious outcome-like feature names are excluded by schema rules. Constant, duplicate, target-copy, and high-cardinality text columns are detected in the pipeline's `fit` step, so these checks are learned separately within each training fold. Numeric values are median-imputed and scaled; categorical values are most-frequent-imputed and one-hot encoded with unknown categories ignored. No synthetic samples are generated: there is no validated augmentation method for the mixed survey data.

## Label and data requirements

Read [LABELING_GUIDELINES.md](LABELING_GUIDELINES.md) before considering training. A supervisor must define the target construct, class definitions, reference procedure, consent, and human adjudication process. The former workbook did not meet that prerequisite. The API and training code are generic engineering scaffolding; they do not create valid mental-health labels.

The removed workbook is not included in automated tests. Before sharing or publishing any data, remove direct identifiers and free-response fields, confirm consent and data-use approval, and review repository history as well as the latest file. Deleting a file from the current version alone does not remove old Git history.

## Requirements

- Python 3.11 or newer
- Install runtime dependencies: `python -m pip install -r requirements.txt`
- Install development dependencies: `python -m pip install -r requirements-dev.txt`

Direct runtime dependencies are pinned in `requirements.txt`; `requirements.lock` records the exact runtime and test dependency resolution used by CI and Docker. Install the locked development environment with `python -m pip install -r requirements-dev.txt`.

## Training (only after labels are approved)

The command requires an external dataset path, target column, approved label schema, and one or more explicitly reviewed predictor columns. Exact repeated predictor profiles with the same label are removed before cross-validation so copies cannot cross folds. Identical profiles with conflicting labels stop training for human resolution. The removed workbook had no valid target and cannot produce a defensible risk model.

## Synthetic software demo

To exercise loading, training, artifact saving/loading, and inference without real survey records, run:

```bash
python -m examples.synthetic_demo
```

By default, the command creates a deterministic artificial spreadsheet and `test_only` label schema in a temporary directory, runs the same training pipeline, predicts one artificial example, prints a report marked `synthetic_test_only`, then removes the temporary files. An explicit `--output-dir` option retains the test-only spreadsheet, schema, report, and model for isolated verification such as CI. The API refuses a `test_only` model unless `ALLOW_TEST_ONLY_ARTIFACT=true` is explicitly set; do not enable that override in a deployed service. The classes are generated by a seeded noisy toy rule from artificial features and are unrelated to mental health. These scores demonstrate code paths only; they are not project results and must not be described as real-data performance. CI prints a compact summary with the synthetic-only notice so the generated software-test scores can be inspected without confusing them for project evidence.

```bash
python -m src.train_model \
  --data /path/to/approved_labeled_survey.xlsx \
  --target approved_target_column \
  --label-schema docs/approved-label-schema.json \
  --feature age \
  --feature sleep_pattern \
  --artifact artifacts/model.joblib \
  --report reports/cv-results.json
```

Repeat `--feature` for each reviewed predictor. The JSON label schema must contain approved class definitions and reviewer metadata; the code rejects test-only schemas outside its tests. Each class must have at least as many examples as the number of CV folds. The training report contains aggregate metrics and schema decisions only; it does not serialize survey rows. Cross-validation scores compare candidate models on the same folds, so the winning score is exploratory and not an independent estimate after model selection. A separate locked test set or nested validation is needed for a final performance claim.

The command reports accuracy, weighted precision/recall/F1, weighted one-vs-rest ROC-AUC, fold means and standard deviations, a confusion matrix, and per-class metrics. It chooses the best candidate by mean weighted F1, using mean accuracy to break ties. This choice is an engineering default, not a clinically justified decision threshold.

## Inference API

The API loads one trusted artifact at startup and exposes:

- `GET /health`
- `POST /predict` with a JSON object containing a `features` object
- `GET /metrics` for process-local request/error counts and cumulative latency
- `GET /docs` for the generated OpenAPI page

Example request (field names must match the trained artifact):

```json
{"features": {"age": 21, "sleep_pattern": "regular"}}
```

Missing feature values are imputed by the trained pipeline. Unknown categorical values are ignored by the encoder. Class probabilities are returned for estimators that support them. Unknown fields, arrays/objects in individual fields, and invalid numeric values are rejected. Request validation responses and application logs do not echo feature values.

The metrics endpoint reports aggregate request and prediction counts, 4xx/5xx counts, and latency totals without labels, identifiers, or request values. Counters are in-memory per process and reset when that process restarts; the metrics scrape itself is counted after its response is formed. Restrict access to the endpoint before deploying the service.

The API cannot start until a model artifact exists. It also rejects artifacts created from `test_only` schemas unless the explicit `ALLOW_TEST_ONLY_ARTIFACT=true` testing override is set. Keep that override for isolated tests only; do not use it with a deployed service.

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

Set `MODEL_PATH` to use a different artifact. Only load artifacts you created and trust; Joblib uses pickle-based serialization.

## Docker

After creating an approved model artifact, build and run the API image:

```bash
docker build -t student-survey-model .
docker run --rm -p 8000:8000 student-survey-model
```

The image excludes the workbook, tests, reports, and screenshots. It includes the model artifact, which may itself encode information about training data; review it before sharing or deploying the image. The service is a research demonstration and is not approved for real student screening. CI runs the image with an explicitly test-only synthetic artifact to verify container startup, health, prediction, and aggregate metrics routes; that artifact is not committed or deployed.

## Tests

```bash
python -m pytest -q
python -m ruff check app.py src tests examples
```

Fixtures are deterministic artificial examples. They verify label/schema validation, missing values, unknown categories, dimensions, CV metric generation, artifact loading, prediction consistency, API behavior, and privacy-safe operational metrics. Passing these checks validates software behavior only, not mental-health prediction or clinical performance.

GitHub Actions also runs the pinned Ruff linter with Python correctness and undefined/unused-name checks before the test suite.

## Limitations

- There is no approved ground-truth risk target or consented labeled dataset in this repository.
- No meaningful model score, fairness claim, clinical validation, or deployment claim is available.
- A small convenience survey would not establish generalization across institutions or student populations.
- Class weighting and the candidate models are baseline choices that require review once valid labels exist.
- Model selection on CV scores is optimistic; independent evaluation must be designed before interpreting performance.

## Engineering decisions

The current implementation addresses invalid target inference and preprocessing leakage through explicit reviewed labels, fold-fitted schema checks and preprocessing, comparable candidate models, whole-pipeline artifact persistence and a validated API. No mental-health accuracy is claimed because the source survey has no approved labels.

**Key trade-off:** The survey pipeline does not perform synthetic augmentation rather than perturb categorical survey answers or fabricate labels. The next scientific decision is a validated target and consented annotation protocol, not a more complex estimator. See the [interview guide](docs/INTERVIEW_GUIDE.md) for a two-minute walkthrough, architecture, technical trade-offs, and follow-up questions.

### Small-sample and identifier safeguards

Identifier and outcome-like feature names are checked across spaces, underscores, hyphens and camelCase. These checks are screening heuristics, not a guarantee of anonymization or leakage detection. Small outer training folds use fewer SVM calibration folds when feasible; when calibration is impossible, that model is explicitly skipped and the report records why. This changes software robustness, not the validity of any clinical claim.

**Inference service safeguards:** Prediction bodies are limited to 16 KB even when streamed; responses are marked no-store and validation does not reflect unexpected input field names. Scikit-learn inference runs in worker threads rather than on the event loop, with a per-process concurrency limit (four by default) and a retryable HTTP 503 when all prediction slots are occupied. This is a local research service—not a clinically validated or internet-hardened product. Use only trusted artifacts; class metadata is checked against the fitted estimator.

**Nested calibration:** For calibrated SVM, the inner calibration estimator wraps the entire schema/preprocessing pipeline, so transformations are fitted inside every inner training fold. Newly trained artifacts accept only features retained by the final fitted selector; discarded identifiers, free responses and outcome-like columns are not part of the inference contract. Existing trusted version-1 artifacts remain loadable, but retrain them before relying on the reduced input contract. No real survey metrics have been changed.

## Synthetic numeric imbalance experiment

Install the optional experimental dependencies, then run a reproducible comparison on artificially generated **numeric-only** data:

```bash
python -m pip install -r requirements-dev.txt -r requirements-experiments.txt
python -m examples.imbalance_benchmark --output reports/imbalance-synthetic.json
```

Five strategies (unweighted, class weights, random oversampling, SMOTE and ADASYN) use identical stratified development folds and a fold-fitted scaler. Resampling is applied to training folds only. Mean development average precision selects one model; only that model is evaluated on the untouched stratified holdout. The output records shapes, class counts, fold metrics and requested oversampling counts. A measured seed-42 run is preserved in [benchmarks/synthetic-imbalance-seed42.json](benchmarks/synthetic-imbalance-seed42.json), with library versions. It selected the unweighted baseline (development average precision 0.5742; selected-model holdout average precision 0.5748). Oversampling did not improve this particular selection metric. These results are deliberately separate from student-model metrics. This is not survey evidence or a justification for augmenting the actual mixed-feature mental-health dataset.

## Local model release and rollback drill

The release registry stores immutable-by-convention versions, checks SHA-256 before loading, validates trusted artifact metadata, and atomically changes a local pointer after validation. For an explicitly synthetic-only demonstration, use the artifacts from `python -m examples.synthetic_demo --output-dir artifacts/synthetic-demo`:

```bash
python -m src.releases --root artifacts/releases --allow-test-only stage v1 artifacts/synthetic-demo/synthetic-model.joblib
python -m src.releases --root artifacts/releases --allow-test-only activate v1
python -m src.releases --root artifacts/releases --allow-test-only stage v2 artifacts/synthetic-demo/synthetic-model.joblib
python -m src.releases --root artifacts/releases --allow-test-only activate v2
python -m src.releases --root artifacts/releases --allow-test-only rollback
python -m src.releases --root artifacts/releases status
```

Set `MODEL_RELEASE_DIR=artifacts/releases` and, only for synthetic testing, `ALLOW_TEST_ONLY_ARTIFACT=true` when starting the API. Restart the service after activation or rollback; `/health` identifies the actual loaded release. The integration tests check activation, rollback, API startup and rejection of a corrupted candidate without changing the pointer. Use a single release operator and trusted local artifacts. This is a local rollout/rollback drill, not distributed deployment, cryptographic signing, automated canary routing or a production medical service.

## Recall-focused synthetic operating-point benchmark

```bash
python -m pip install -r requirements-dev.txt -r requirements-experiments.txt
python -m examples.threshold_benchmark --output reports/threshold-study.json
```

The benchmark expands the five original imbalance strategies with random forest, balanced random forest and histogram gradient boosting. Each generated dataset contains the same design of 600 numeric synthetic samples (12 features), split into 450 development and 150 untouched holdout rows. For each seed, five identical stratified development folds produce out-of-fold probabilities; the highest mean fold average precision chooses the model. Pooled development out-of-fold predictions select the threshold maximizing F2 (recall-weighted F-score), with deterministic tie handling. No holdout labels are used when selecting either. The original strategy selected on development data at threshold 0.5 and the expanded strategy at both its default and tuned thresholds are evaluated only after selection. Fixed paired, stratified bootstrap intervals for tuned-minus-original differences capture conditional holdout sampling uncertainty, not uncertainty for real student populations.

The [recorded benchmark](benchmarks/synthetic-threshold-study.json) includes per-seed results, model selections, thresholds, confusion matrices, ROC-AUC, average precision, precision, recall, F1 and F2, plus 500 paired bootstrap replicates per seed. The five new synthetic seeds 101, 202, 303, 404, 505 are summarized below (seed 42 was previously benchmarked, so it is reported separately but excluded from these averages):

| Holdout mean across five new synthetic datasets | Original strategies, 0.5 | Expanded models, 0.5 | Expanded, tuned F2 threshold |
|---|---:|---:|---:|
| Average precision | 0.5581 | 0.5861 | 0.5861 |
| ROC-AUC | 0.8484 | 0.8665 | 0.8665 |
| Precision | 0.7816 | 0.8250 | 0.3924 |
| Recall | 0.3708 | 0.3708 | 0.6725 |
| F1 | 0.4829 | 0.4666 | 0.4771 |
| F2 | 0.4067 | 0.4021 | 0.5677 |

Expanded model selection improved mean AP descriptively, but not on every seed. Threshold tuning improved mean recall by 30.17 percentage points and F2 by 16.10 points versus the original strategy, at the cost of substantially lower precision; F1 did not improve. AP and ROC-AUC do not change merely by changing a threshold. The report includes dispersion and per-seed conditional confidence intervals; it is **not** evidence of clinical effectiveness, a validated screening threshold, or a guarantee of improvement on actual student data. A real model still requires consented data, explicit validated labels, independent external validation, and domain-approved decision criteria.

## Synthetic calibration, prediction sets and robustness audit

```bash
python -m examples.calibration_robustness --output-dir reports/calibration-robustness
```

Five additional fixed synthetic seeds (606, 707, 808, 909, 1010) use disjoint 360-row model-development, 90-row conformal-calibration, and 150-row holdout partitions. Base model selection compares the eight earlier strategies using five development folds and mean average precision. For the chosen base, raw probability, sigmoid and isotonic alternatives are compared using development out-of-fold log loss. Each outer calibration fold fits its own inner three-fold calibration of the complete estimator (including preprocessing and any sampler); the selected model is refit on development rows only. Base selection and calibration selection share the development set, so the development scores themselves are not independent estimates. A separate conformal partition is touched only after model and F2 threshold selection. The holdout is never used to select the model, calibrator or decision threshold.

The [benchmark summary](benchmarks/calibration-robustness/summary.json) and per-seed files record Brier score, log loss, fixed 10-bin expected calibration error (ECE), AP, ROC-AUC, tuned operating points, reliability bins, and set coverage/size overall and by class. Clean holdout means:

| Probability/operating-point metric | Raw selected base | Development-selected calibration |
|---|---:|---:|
| Log loss (lower better) | 0.2505 | 0.2426 |
| Brier score (lower better) | 0.0666 | 0.0668 |
| ECE (lower descriptive estimate) | 0.0455 | 0.0395 |
| Average precision | 0.5789 | 0.5605 |
| ROC-AUC | 0.8232 | 0.8219 |
| Precision at development F2 threshold | 0.4637 | 0.4970 |
| Recall at development F2 threshold | 0.5900 | 0.5525 |
| F2 | 0.5420 | 0.5248 |

Calibration modestly improved mean clean log loss, but did not improve every metric. The selected calibrator was sigmoid on three seeds, isotonic on one and raw on one. The 10-bin ECE is a small-sample descriptive estimate, not a reliability guarantee.

Split-conformal sets use score `1 - predicted probability of the true label` and the finite-sample corrected 90% order statistic, separately for marginal and class-conditional thresholds. If a class has too few calibration observations to attain the requested rank, the bounded-score fallback includes that class conservatively. The audit preserves empty and two-label sets; it never forces a decision. A prediction set is not a clinically validated uncertainty estimate.

| Clean holdout coverage (mean across 5 seeds) | Marginal sets | Class-conditional sets |
|---|---:|---:|
| Overall empirical coverage | 91.20% | 90.93% |
| Positive-class empirical coverage | 34.42% | 85.92% |
| Both-label fraction | 1.73% | 53.47% |

Aggregate coverage can conceal poor minority-class coverage. Class-conditional sets improve empirical positive-class coverage here at substantial cost in decisiveness; 90% is a nominal target, not an observed class-specific guarantee. The experiment also applies fixed Gaussian noise at half of each development feature's standard deviation and a fixed half-SD shift to the first two features. The selected model, threshold, and calibration/conformal quantiles are never updated using these stress cases. For example, Gaussian noise reduced mean selected AP from 0.5605 to 0.4848 and class-conditional overall coverage from 90.93% to 85.87%. The threshold grid is a descriptive sensitivity analysis only; it is **not** used to select another threshold. Conformal guarantees require appropriate exchangeability assumptions; synthetic data and feature perturbation do not establish them for real populations.

All results are from artificial numeric data. No model, screening threshold, treatment guidance, or clinical coverage claim is validated for actual students.
