# Changelog

## 1.1.0 - Hybrid fraud intelligence platform

This release extends the tested supervised pipeline into a hybrid investigation platform. The original notebook workflow, validation, training, prediction, and comparison commands remain available.

### Why these changes

The previous application scored claims with one classifier and a Streamlit demo. Insurance fraud operations also need known red flags, relationship checks, evidence review, explanations, and a human investigation queue. The sample dataset cannot support health, life, or deepfake detection, so those areas are documented as future work rather than claimed as complete.

### Files created

- `config/rules.yaml`
- `fraud_detection/rules.py`
- `fraud_detection/graph.py`
- `fraud_detection/documents.py`
- `fraud_detection/explain.py`
- `fraud_detection/engine.py`
- `fraud_detection/cases.py`
- `fraud_detection/auth.py`
- `fraud_detection/api.py`
- `tests/test_hybrid.py`
- `.env.example`
- `CHANGELOG.md`
- `RESEARCH_AND_ROADMAP.md`

### Files modified

- `.gitignore`
- `Dashboard.py`
- `README.md`
- `pyproject.toml`
- `fraud_detection/__init__.py`
- `fraud_detection/cli.py`
- `fraud_detection/config.py`
- `fraud_detection/evaluate.py`
- `fraud_detection/models.py`
- `fraud_detection/pipeline.py`
- `fraud_detection/schema.py`
- `fraud_detection/explain.py` was created in this release and then updated to read importances from a calibrated classifier.

### Files removed

None.

### Features introduced

- Hybrid engine combining calibrated supervised probability, Isolation Forest anomaly rank, YAML rules, NetworkX relationship scoring, and document indicators
- Explainable assessments with reasons, evidence, investigation steps, and a human-review disclaimer
- SQLite case management with notes, assignment, status, and audit log
- Flask API with API-key authentication and role checks
- CLI commands `assess` and `serve`
- Investigator dashboard for ranked claims, explanations, and case notes
- Dashboard sample-file loader and default review of the highest-risk claim
- Logistic regression added to the supported model list

### Existing functionality improved

- Evaluation now reports false-positive rate, false-negative rate, PR-AUC, and Brier score
- Model comparison includes the new metrics
- Single-claim scoring no longer fails when a categorical field is missing on that one row
- Dashboard now uses the hybrid engine and investigation store

### Algorithms implemented

- Sigmoid probability calibration via `CalibratedClassifierCV`
- Isolation Forest unsupervised anomaly detection
- Configurable motor red-flag rules
- Claim-attribute graph analytics
- SHA-256 duplicate evidence detection and EXIF/software metadata indicators
- Weighted operational scoring distinct from calibrated fraud probability
- Percentile review bands derived from training operational scores

### Architecture changes

Detection components are separate modules. The original `FraudDetectionPipeline` remains the supervised train/predict path. `HybridFraudEngine` orchestrates the additional detectors and writes investigator-facing assessments.

### Security improvements

- API-key authentication with constant-time comparison
- Role checks for analyst, investigator, and admin
- Environment-based secrets via `.env.example`
- Evidence file type and size limits
- Audit logging of assessments, case changes, and notes
- Gitignore entries for `data/` and `.env`

### Database changes

New SQLite schema for `cases`, `notes`, and `audit_log`. Created automatically at `data/fraud_ops.db`.

### Dependencies

Added runtime dependencies: Flask, NetworkX, Pillow, PyYAML. Existing dashboard extras remain matplotlib, seaborn, and Streamlit.

### Bugs fixed

- Graph scoring no longer double-counts claims that are already in history
- API-key comparison no longer crashes when key lengths differ
- Prediction validation allows a single claim with missing categorical values
- Case status updates reject unsupported statuses

### Tests performed

- Existing schema, preprocess, and pipeline tests
- New tests for rules, graph de-duplication, document hashing, hybrid explanations, case store, API auth, role denial, and CLI assess
- Full suite: 28 tests passed
- Sample-file commands: validate, train, compare, predict, assess
- API smoke test: missing key 401, investigator audit 403, admin audit 200

### Performance comparisons on `insurance_data.csv`

Hold-out split: 800 train / 200 test, `random_state=42`. These figures describe this public sample only.

Uncalibrated supervised comparison, ranked by test F1:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | FNR | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistic_regression | 0.825 | 0.617 | 0.755 | 0.679 | 0.804 | 0.582 | 0.152 | 0.245 | 0.160 |
| decision_tree | 0.810 | 0.600 | 0.673 | 0.635 | 0.736 | 0.460 | 0.146 | 0.327 | 0.146 |
| ada_boost | 0.810 | 0.608 | 0.633 | 0.620 | 0.773 | 0.514 | 0.132 | 0.367 | 0.136 |
| random_forest | 0.830 | 0.692 | 0.551 | 0.614 | 0.800 | 0.544 | 0.079 | 0.449 | 0.134 |

The original production default remains the notebook decision tree. On this split, logistic regression had the highest F1.

Calibrated decision tree used by the hybrid engine on the same split:

- Accuracy 0.775
- Precision 0.625
- Recall 0.204
- F1 0.308
- ROC-AUC 0.783
- PR-AUC 0.528
- Brier 0.143
- FPR 0.040
- FNR 0.796

Calibration improved ranking metrics relative to the uncalibrated tree and reduced the default 0.5-threshold recall. Investigators should rank by operational risk or probability, not treat the 0.5 label as the operating point.

Hybrid operational review bands on the 1,000-row sample, using training percentiles:

- HIGH: 50 claims, 68% labeled `Y`
- MEDIUM: 150 claims, 53% labeled `Y`
- LOW: 800 claims, 17% labeled `Y`

These label rates are sample diagnostics, not a production detection claim. The file may contain synthetic signal, and labels were used only after scoring to describe the ranking.

### Known limitations

- No health, life, property, OCR, or deepfake models
- No live policy, claims, CRM, or fraud-bureau integrations
- No multi-tenant isolation or enterprise identity provider
- Document intelligence does not include forensic deepfake classifiers
- SHAP/LIME are not installed
- Sample data are insufficient for a commercial performance claim

## 1.0.0 - Production supervised pipeline

- Converted `detectFraud.ipynb` into a validated training and scoring package
- Added schema checks, leakage-safe preprocessing, CLI, tests, and dashboard scoring
