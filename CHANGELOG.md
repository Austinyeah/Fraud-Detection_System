# Changelog

## 1.3.0 - Claim stories and plain-language explanations

This release adds a grounded analysis and storytelling layer to the investigator console. Detection scores are unchanged. Explanations, charts, and answers are generated from the loaded claim, the hybrid assessment, and peer claims in the same book.

### Why these changes

The previous dashboard showed scores, tables, and charts, but left users to interpret technical outputs. Investigators, managers, and non-specialists need a clear account of what was examined, what was found, why it matters, and what should happen next, without treating a warning sign as confirmed fraud.

### Files created

- `dashboard/storytelling.py`
- `dashboard/reports.py`
- `app_pages/analysis.py`
- `tests/test_storytelling.py`

### Files modified

- `Dashboard.py`
- `README.md`
- `CHANGELOG.md`
- `pyproject.toml`
- `dashboard/charts.py`
- `dashboard/components.py`
- `dashboard/theme.py`
- `app_pages/overview.py`
- `app_pages/analytics.py`
- `app_pages/network.py`
- `app_pages/investigation.py`
- `app_pages/reports.py`

### Features introduced

- Automatic claim stories that answer what was examined, what was found, what appears normal or unusual, and what should happen next
- Three explanation levels: simple, investigator, and technical
- Finding-driven charts selected from the claim's available fields and recorded links
- “What does this mean?” sections under significant charts
- Grounded question answering over the recorded analysis
- Text, HTML, and PDF report downloads
- Portfolio plain-language summaries on the overview and reports pages

### Tests performed

- Existing schema, preprocess, pipeline, hybrid, and dashboard metric tests
- New storytelling tests for grounded narratives, missing information, question answering, chart explanations, and PDF/HTML export
- Full suite: 33 tests passed

### Known limitations

- Question answering uses the recorded analysis. A hosted language-model API is not configured.
- SHAP and LIME remain uninstalled; technical reports say so and use model factor contributions instead.
- PDF reports are text exports generated with matplotlib.
- Confirmed fraud, recoveries, and savings remain unavailable.

## 1.2.0 - Enterprise investigator dashboard

This release replaces the single-page Streamlit demo with a multipage investigator console. Detection, case management, and API behaviour are unchanged. Dashboard figures are computed from the loaded claims file and the SQLite case store.

### Why these changes

The previous dashboard scored a file and showed raw tables. Investigators need a consistent workspace for portfolio review, claim investigation, analytics, network links, evidence, reports, and audit history. Confirmed fraud outcomes are still not recorded, so the new screens omit those figures instead of inventing them.

### Files created

- `.streamlit/config.toml`
- `dashboard/__init__.py`
- `dashboard/theme.py`
- `dashboard/metrics.py`
- `dashboard/charts.py`
- `dashboard/state.py`
- `dashboard/components.py`
- `app_pages/overview.py`
- `app_pages/analytics.py`
- `app_pages/network.py`
- `app_pages/claims.py`
- `app_pages/cases.py`
- `app_pages/investigation.py`
- `app_pages/evidence.py`
- `app_pages/reports.py`
- `app_pages/activity.py`
- `app_pages/settings.py`
- `tests/test_dashboard_metrics.py`

### Files modified

- `Dashboard.py`
- `README.md`
- `CHANGELOG.md`
- `pyproject.toml`
- `fraud_detection/engine.py`

### Features introduced

- Multipage navigation for intelligence, operations, and platform settings
- Shared dark visual language for headers, metric cards, tables, and charts
- Executive overview with real claim counts, claimed amounts, and review-queue status
- Plotly risk, trend, amount, indicator, state, component, and network charts
- Claim investigation workspace with overview, risk, evidence, and workflow tabs
- Case queue, evidence review, report export, and audit activity pages
- Empty states for confirmed fraud, recoveries, and savings

### Existing functionality improved

- Scoring is cached in session state and cases are upserted only when the scoring key changes
- Sample-file loading remains available from the sidebar and `?sample=1`
- Assessments now include the graph payload used by the network and investigation views

### Dependencies

Dashboard extras now include Streamlit 1.40+ and Plotly 5.24+. Matplotlib and seaborn remain available for the original extras.

### Tests performed

- Existing schema, preprocess, pipeline, and hybrid tests
- New dashboard metric tests for portfolio totals, unavailable outcomes, joins, indicators, and network edges
- Browser review of overview, claims, cases, investigations, analytics, network, evidence, reports, activity, and settings on the sample book
- Desktop, tablet, and mobile viewport checks

### Known limitations

- The Streamlit console has no login screen; API authentication remains separate
- Light mode is not offered because Streamlit's configured dark theme left tables and controls unreadable under a partial CSS override
- Street-level incident locations in the sample file are unique and are not mapped
- Confirmed fraud, recoveries, and savings remain unavailable until the case store records those outcomes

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
