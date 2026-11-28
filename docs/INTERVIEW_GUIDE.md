# Interview guide — student survey ML pipeline

Use this explanation to describe the engineering that exists today. Do not present it as a validated mental-health risk model: the source survey has no approved target or reviewed labels, and the repository intentionally contains no trained artifact or real performance results.

## 30-second explanation

“I audited a student survey classifier and found that its previous workflow treated a free-response field as the target, leaked preprocessing across validation folds, and reported hard-coded results. I replaced it with an explicit-label training pipeline: reviewers must supply an approved target schema and a reviewed feature list; duplicate profiles are handled before splitting; schema filtering, imputers, encoding, scaling, and each estimator are fitted inside cross-validation. The selected fitted pipeline can be saved and served through FastAPI. I have not reported mental-health metrics because there is no approved ground truth.”

## Two-minute explanation

“The original survey does not define a human-validated screening outcome. A consent question is not a risk label, and a free-response answer should not be converted into one without an approved rubric and review process. I removed the workbook from the public repository history and wrote labeling guidelines that require an accountable reviewer to define the construct, classes, reference process, time window, consent, and adjudication rules before training.

“The training command now requires the dataset path, target column, approved label schema, and one or more reviewed feature columns. It rejects missing or unapproved labels, drops identifier-like fields, removes exact repeated feature profiles before cross-validation, and stops if the same profile has conflicting labels. A scikit-learn pipeline fits the remaining target-copy, constant, duplicate-column, and high-cardinality checks within each fold, followed by numeric median imputation and scaling or categorical imputation and one-hot encoding. Unknown categories are ignored at inference.

“I compare a prior baseline with logistic regression, decision tree, random forest, calibrated SVM, and gradient boosting using the same stratified folds. The report includes weighted classification metrics, one-vs-rest ROC-AUC, fold means and standard deviations, out-of-fold confusion and per-class summaries, plus a model-selection caveat. The complete preprocessing and estimator pipeline is saved together and loaded by a FastAPI service. The API emits structured request logs and exposes data-free aggregate request, error, and latency metrics; counters are in-memory per process. Tests exercise this with artificial labels only. The service is not ready for real screening until approved labels exist, and its cross-validation winner is not an independent performance estimate.”

## Architecture to explain

```text
External approved dataset + explicit target + reviewed features
                         │
                         ▼
       Label-schema and class validation
                         │
                         ▼
 Remove repeated profiles; reject conflicting labels
                         │
                         ▼
 Stratified CV: schema selector → ColumnTransformer → model
                         │
                         ├── Dummy prior baseline
                         ├── Logistic regression
                         ├── Decision tree / random forest
                         ├── Calibrated SVM
                         └── Gradient boosting
                         │
                         ▼
 CV comparison + out-of-fold summary (exploratory)
                         │
                         ▼
 Refit complete pipeline → trusted Joblib artifact → FastAPI
```

## Dataset and label status

- The former public workbook contained student survey responses, identifying fields, and free-response content. It has been removed from the current GitHub branch and its reachable Git history.
- The workbook did not provide a validated mental-health risk target. No class labels, performance metrics, fairness claims, or individual-level predictions are available to defend.
- The demo generator creates a separate seeded noisy toy target from artificial features; its scores measure only how the pipeline behaves against that artificial rule.
- Training requires a separately approved dataset and a JSON schema containing exact class values, definitions, reference procedure, and reviewer approval metadata.
- The training CLI accepts only an approved label schema. Unit tests use a private test-only flag with artificial labels; those labels do not represent students or mental-health outcomes.

## Implementation details and trade-offs

### Why preprocessing is inside the pipeline

Each cross-validation split fits its own feature selector, imputers, one-hot encoder, scaler, and estimator using only that split's training partition. This prevents validation-fold information from influencing learned preprocessing. Deterministic identifier-name exclusions and duplicate-profile cleanup happen before CV; data-derived feature filtering remains inside the pipeline.

### Why require an explicit feature list

An allowlist makes the predictor schema reviewable and prevents accidental inclusion of every column in a newly supplied spreadsheet. The CLI accepts repeated `--feature` options. Identifier-like names are excluded automatically, and the fitted selector also removes exact target copies, all-missing or constant columns, duplicate columns, suspicious outcome-like names, and high-cardinality text.

### Why handle duplicate profiles before splitting

Identical profiles could otherwise appear in both training and validation folds and make scores look better than they are. Repeated profiles with the same label are counted and reduced to one row. If a profile has different labels, the code stops because that disagreement needs human resolution, not an arbitrary choice.

### Why compare these models

The prior baseline establishes a simple reference. Logistic regression is interpretable and regularized; trees and random forests capture nonlinear interactions; calibrated SVM provides a margin-based comparison with probabilities; gradient boosting supplies another nonlinear baseline. These are engineering candidates, not clinically selected models. The best mean weighted F1 is chosen, with mean accuracy as a tie-breaker.

### How to discuss the metrics honestly

All candidates use the same stratified folds. The report's fold standard deviations describe variation across those folds, while the selected model's out-of-fold confusion matrix and class report summarize predictions made on held-out folds. Because those same folds were used to select the winner, the winning comparison is exploratory and optimistic. An independent test set or nested validation plan is required before making a final generalization claim. ROC-AUC is included only as a ranking metric; it does not set a clinically meaningful decision threshold.

### Why synthetic augmentation is omitted

Adding Gaussian noise to encoded categories can create invalid responses, and generating target labels without an approved method fabricates ground truth. The current project has no validated augmentation method for mixed survey features, so it does not synthesize samples.

## Questions you may be asked

### “What was the biggest modeling flaw?”

“There was no validated target, and the old script used the last free-response field as though it were one. It also fitted preprocessing before validation and printed results that were not computed by the code. I removed those claims and made a reviewed target definition a hard prerequisite.”

### “How do you know there is no leakage now?”

“The data-derived schema selector and preprocessing are steps in the estimator pipeline passed to cross-validation, so each fold learns them on its training partition. I also remove identical predictor profiles before splitting and reject conflicting labels. These controls address the leakage paths represented by this dataset; they do not prove the absence of every possible proxy or repeated-person leakage. Feature review and study-specific split design remain necessary.”

### “Why not use SMOTE?”

“The current project has no approved labels, and the predictors mix numeric and categorical survey values. Applying ordinary numeric interpolation or noise could create invalid responses. I would only add an augmentation method after the label protocol and feature semantics are approved, and I would fit it inside each training fold.”

### “Can the API return a mental-health risk prediction today?”

“No. There is no approved labeled dataset or project model artifact. The API fails startup without an artifact and rejects artifacts marked `test_only` by default. The tests and container smoke check explicitly opt in to a temporary artificial artifact to verify software behavior only.”

### “What does the current test result prove?”

“The 18 tests cover the synthetic model pipeline, label and feature validation, duplicates, missing values, model persistence and inference, FastAPI request and error behavior, and data-free API metrics. The synthetic demo also runs spreadsheet loading through prediction using temporary test-only files, and CI smoke-tests the container using a clearly synthetic artifact. These verify software behavior, not clinical validity, fairness, external generalization, or real prediction performance.”

### “What would you do next?”

“First obtain approval for the construct, consent, reference process, and label-review protocol. Then create protected labels, audit class balance and duplicate participants, define an independent evaluation design, and only then train and report results. Before deployment, I would also build and run the container with a reviewed artifact, evaluate access controls and monitoring, and keep the service out of real screening until domain approval.”

### “What does the API metrics endpoint measure?”

“GET /metrics exposes aggregate request and prediction counts, 4xx/5xx counts, and cumulative latency, without labels, identifiers, or feature values. The counters are process-local and reset on restart; they are not a multi-worker or durable monitoring system. I would restrict endpoint access and connect a shared metrics backend before production use.”

## Evidence to point to

- [Training pipeline](../src/train_model.py)
- [Feature-schema checks](../src/feature_schema.py)
- [Label validation](../src/labels.py)
- [Inference and artifact loading](../src/inference.py)
- [API service](../app.py)
- [Synthetic-only model tests](../tests/test_modeling.py)
- [API behavior tests](../tests/test_api.py)
- [Clearly marked synthetic demo](../examples/synthetic_demo.py)
- [Labeling prerequisites](../LABELING_GUIDELINES.md)
