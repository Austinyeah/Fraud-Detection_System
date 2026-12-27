# Claims Fraud Intelligence Platform

Hybrid insurance-claim fraud assessment for motor claims. The original exploratory analysis remains in [`detectFraud.ipynb`](detectFraud.ipynb). This repository now provides a tested pipeline, a hybrid detection engine, investigator case management, and an authenticated API.

A high risk score is an investigation aid. It is not proof of fraud and must not be used on its own to deny a claim.

## Problem being solved

Motor claims fraud includes staged accidents, exaggerated damage, inconsistent incident details, repeated relationships across claims, and manipulated supporting evidence. A single classifier cannot cover those patterns. This platform combines:

- a calibrated supervised model trained on labeled claims
- configurable red-flag rules
- Isolation Forest anomaly scores
- a claim-relationship graph
- document and image evidence checks

Each assessment returns an operational risk score, a separate calibrated fraud probability, contributing factors, and recommended investigation steps.

## Key capabilities

- CSV validation, training, prediction, and model comparison
- Hybrid claim assessment with human-readable explanations
- Configurable YAML rules in [`config/rules.yaml`](config/rules.yaml)
- Relationship scoring across location, ZIP, policy, and vehicle identity
- Duplicate-file hashing and image metadata indicators
- SQLite investigation cases, notes, assignment, status, and audit log
- Flask API with API-key roles: `analyst`, `investigator`, `admin`
- Streamlit investigator dashboard

## Architecture

```text
Claims CSV / API payload
        |
        v
 Schema validation
        |
        +--> Calibrated supervised model ---- fraud_probability
        +--> Isolation Forest --------------- anomaly score
        +--> YAML rules engine -------------- rule hits
        +--> NetworkX claim graph ----------- relationship score
        +--> Document intelligence ---------- evidence indicators
        |
        v
 Weighted operational risk score
        |
        +--> Explanation + investigation steps
        +--> Claim story, three explanation levels, and grounded Q&A
        +--> Case queue for human review
```

The supervised probability and the operational risk score are different quantities. The probability is the calibrated model output. The operational score is a configurable weighted combination of model, rules, anomaly, graph, and document signals. Review bands default to the 80th and 95th percentiles of training operational scores.

## Technology stack

- Python 3.10+
- pandas, scikit-learn, joblib
- NetworkX, PyYAML, Pillow, Flask, SQLite
- Streamlit dashboard with Plotly charts (optional extra)
- pytest

## Hybrid detection methodology

1. Validate required claim columns. `?` is treated as missing.
2. Fit preprocessing on training data only. Identifier and high-cardinality fields used by the notebook remain excluded from the supervised model, but location, ZIP, policy number, and vehicle fields are retained for graph analysis.
3. Calibrate the selected classifier with sigmoid calibration.
4. Score Isolation Forest anomalies against the training distribution.
5. Evaluate enabled YAML rules.
6. Link claims that share location, ZIP, policy number, or vehicle identity.
7. If evidence files are supplied, hash them, check type and size limits, and inspect image metadata.
8. Combine component scores with the YAML weights.
9. Write an explanation that distinguishes correlation from evidence of wrongdoing.

## Explainable assessment

Every assessment includes:

- claim identifier
- operational risk score
- risk category: `LOW`, `MEDIUM`, or `HIGH`
- calibrated fraud probability
- component scores
- reasons, detection method, and supporting evidence
- recommended investigation steps
- a disclaimer that human review is required for medium and high risk claims

Model feature importances are correlations. SHAP and LIME are not bundled because they are not installed in the current environment; the platform uses rule evidence, graph links, anomaly rank, document indicators, and model feature contributions instead.

## Installation

```bash
python -m pip install -e ".[dev,dashboard]"
```

Copy [`.env.example`](.env.example) to `.env` locally if you run the API. Do not commit real secrets.

## Configuration

| Variable | Purpose |
| --- | --- |
| `FRAUD_API_KEYS` | Comma-separated `role:secret` pairs |
| `FRAUD_DB_PATH` | SQLite case database path |
| `FRAUD_ENGINE_PATH` | Saved hybrid engine path |
| `FRAUD_API_HOST` | API bind host |
| `FRAUD_API_PORT` | API bind port |

Rules and scoring weights live in `config/rules.yaml`.

## Running the application

Validate:

```bash
python -m fraud_detection validate --data insurance_data.csv
```

Train the original supervised pipeline:

```bash
python -m fraud_detection train --data insurance_data.csv --output artifacts --model decision_tree
```

Compare supported models:

```bash
python -m fraud_detection compare --data insurance_data.csv --output artifacts/model_comparison.csv
```

Supported `--model` values: `decision_tree`, `ada_boost`, `random_forest`, `voting`, `svc`, `knn`, `gradient_boost`, `sgb`, `logistic_regression`.

Score with a saved supervised model:

```bash
python -m fraud_detection predict --model-path artifacts/model.joblib --data insurance_data.csv --output artifacts/predictions.csv
```

Run hybrid assessment and open investigation cases:

```bash
python -m fraud_detection assess --data insurance_data.csv --output artifacts/assessments.json --output-dir artifacts --model decision_tree
```

Start the dashboard:

```bash
streamlit run Dashboard.py
```

Upload a labeled CSV, or use **Load sample book**. You can also open `http://localhost:8501/?sample=1` to load `insurance_data.csv` automatically.

The investigator console is a multipage Streamlit app:

- **Overview**: portfolio counts, claimed amounts, risk distribution, incident-date trend, rule indicators, review queue, recent audit events, and a plain-language book summary
- **Analysis**: claim story, simple/investigator/technical explanations, finding-driven charts, claim comparison, grounded question answering, and report downloads
- **Analytics**: filterable charts, state choropleth, incident-type breakdown, supervised hold-out metrics, and “What does this mean?” explanations
- **Network**: shared-attribute links among claims
- **Claims**: searchable, sortable, paginated register
- **Cases**: investigation queue for medium and high risk claims
- **Investigations**: claim story, claim record, detector scores, explanations, evidence notes, and case workflow
- **Evidence**: hash and metadata checks for uploaded files
- **Reports**: executive summary plus simple, investigator, and technical claim reports in text, HTML, and PDF
- **Activity**: audit trail
- **Settings**: data contract and operating limits

Dashboard figures come from the scored file and the SQLite case store. Confirmed fraud, recoveries, and amounts prevented are not stored, so those metrics are shown as unavailable rather than estimated. The sample file is labeled demonstration data.

The explanation engine writes stories and answers from the recorded claim, assessment, and peer claims. It does not invent evidence or treat a warning sign as confirmed fraud. Question answering is grounded in that analysis. A hosted language-model API is not required and is not configured. SHAP is not installed; technical reports say so and use the available model factor contributions instead.

Start the API after setting `FRAUD_API_KEYS` and fitting a hybrid engine:

```bash
export FRAUD_API_KEYS="investigator:replace-me,admin:replace-me"
python -m fraud_detection serve --host 127.0.0.1 --port 8080
```

## API documentation

All `/v1/*` routes require header `X-API-Key`.

| Method | Path | Roles | Purpose |
| --- | --- | --- | --- |
| GET | `/health` | none | Liveness check |
| POST | `/v1/claims/assess` | analyst, investigator, admin | Assess claims and open medium/high cases |
| GET | `/v1/cases` | investigator, admin | List cases |
| GET | `/v1/cases/<case_id>` | investigator, admin | Case detail and notes |
| POST | `/v1/cases/<case_id>/notes` | investigator, admin | Add a note |
| POST | `/v1/cases/<case_id>/status` | investigator, admin | Update status or assignee |
| GET | `/v1/audit` | admin | Read audit events |

Example assess body:

```json
{
  "claims": [{ "months_as_customer": 328, "policy_csl": "250/500" }],
  "documents": { "521585": ["evidence/photo.jpg"] }
}
```

The claims objects must contain the required scoring columns listed below.

## Database setup

The case store creates `data/fraud_ops.db` automatically. Tables: `cases`, `notes`, `audit_log`. The `data/` directory is gitignored.

## Inputs

Training CSV columns required:

- Policy and customer fields: `months_as_customer`, `policy_csl`, `policy_deductable`, `policy_annual_premium`, `umbrella_limit`, `insured_sex`, `insured_education_level`, `insured_occupation`, `insured_relationship`, `capital-gains`, `capital-loss`
- Incident fields: `incident_type`, `collision_type`, `incident_severity`, `authorities_contacted`, `incident_hour_of_the_day`, `number_of_vehicles_involved`, `property_damage`, `bodily_injuries`, `witnesses`, `police_report_available`
- Claim amounts: `injury_claim`, `property_claim`, `vehicle_claim`
- Label: `fraud_reported` with values `Y` or `N`

Graph and rules also use `policy_number`, `policy_bind_date`, `incident_date`, `incident_location`, `insured_zip`, `auto_make`, `auto_model`, and `auto_year` when present.

## Testing

```bash
python -m pytest
```

## Example workflow

1. Validate `insurance_data.csv`.
2. Compare models and inspect hold-out precision, recall, F1, ROC-AUC, PR-AUC, Brier score, FPR, and FNR.
3. Run `assess` to produce explanations and open cases.
4. Review medium and high risk claims in the dashboard or API.
5. Record notes and keep the claim in human review until an investigator decides.

## Security and privacy

- API keys are compared with a constant-time digest check.
- Role checks separate assessment, investigation, and audit access.
- Secrets belong in environment variables, not source control.
- Uploaded evidence is type- and size-checked.
- The sample dataset is a public teaching file. A production deployment still needs a lawful basis, retention schedule, access logging, encryption in transit, and a DPIA before using real claimant data.
- UK GDPR Article 22 restricts solely automated decisions with legal or similarly significant effects. This platform is designed to support investigators, not to auto-deny claims.

## Limitations

- The bundled file has 1,000 motor claims and is not a substitute for an insurer's production book. Public analysis has also questioned whether some of its categorical signal is synthetic.
- Health, life, property, OCR, deepfake detection, and live insurer-system integrations are not implemented.
- Graph links use only identifiers present in the claim file. Phone numbers, bank accounts, repairers, and medical providers are not in the sample data.
- Document checks currently cover hashes, file constraints, and image metadata. They do not prove AI generation or forgery.
- Hold-out metrics describe this sample split only. They do not demonstrate production fraud-detection performance.
- Multi-tenancy, encryption at rest, and enterprise SSO are not implemented.

## Future development

See [`RESEARCH_AND_ROADMAP.md`](RESEARCH_AND_ROADMAP.md).

## Project layout

- `detectFraud.ipynb`: original exploratory analysis
- `fraud_detection/`: production and hybrid package
- `config/rules.yaml`: rules and scoring weights
- `tests/`: automated tests
- `Dashboard.py`: multipage investigator console
- `dashboard/`: design system, metrics, charts, and session state
- `app_pages/`: overview, analysis, claims, investigations, analytics, and related pages
- `dashboard/storytelling.py`: grounded stories, three explanation levels, and question answering
- `insurance_data.csv`: sample training data
- `CHANGELOG.md`: development history
- `RESEARCH_AND_ROADMAP.md`: industry research and roadmap
