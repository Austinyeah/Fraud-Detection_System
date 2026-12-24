# Insurance Claim Fraud Detection

Production training and scoring pipeline for the insurance-claim fraud analysis in [`detectFraud.ipynb`](detectFraud.ipynb).

The notebook is the exploratory source. This package turns that workflow into a repeatable program with explicit inputs, outputs, validation, and tests.

## What the analysis does

The original notebook:

1. Loads `insurance_data.csv`.
2. Treats `?` as missing and fills selected categorical gaps.
3. Drops identifier, location, and high-cardinality vehicle fields.
4. Drops `age` and `total_claim_amount` after the correlation review.
5. Encodes categoricals and compares SVC, KNN, decision tree, random forest, AdaBoost, gradient boosting, stochastic gradient boosting, and a voting ensemble.

On the notebook hold-out split, the tuned decision tree and AdaBoost models had the best test accuracy (0.78). The production default is the tuned decision tree.

## Production changes

The package keeps the notebook's feature decisions and model family, and makes the run reliable:

- Schema checks fail fast on missing columns, bad labels, and non-numeric claim amounts.
- Imputation, encoding, and scaling are fit on training data only.
- Unknown categories at scoring time are ignored instead of crashing.
- The same fitted pipeline is reused for training, evaluation, and prediction.
- Artifacts are written as `model.joblib` and `metrics.json`.

## Inputs

Training CSV columns required:

- Policy and customer fields: `months_as_customer`, `policy_csl`, `policy_deductable`, `policy_annual_premium`, `umbrella_limit`, `insured_sex`, `insured_education_level`, `insured_occupation`, `insured_relationship`, `capital-gains`, `capital-loss`
- Incident fields: `incident_type`, `collision_type`, `incident_severity`, `authorities_contacted`, `incident_hour_of_the_day`, `number_of_vehicles_involved`, `property_damage`, `bodily_injuries`, `witnesses`, `police_report_available`
- Claim amounts: `injury_claim`, `property_claim`, `vehicle_claim`
- Label: `fraud_reported` with values `Y` or `N`

Prediction CSVs use the same feature columns. `fraud_reported` is optional.

`?` is treated as missing. Extra unused columns such as `policy_number` are ignored.

## Outputs

`train` writes:

- `artifacts/model.joblib`: fitted preprocessing + model pipeline
- `artifacts/metrics.json`: train/test accuracy, precision, recall, F1, ROC AUC, confusion matrix, and classification report

`predict` writes a CSV with:

- `fraud_prediction`: `Y` or `N`
- `fraud_probability`: score for the fraud class

## Setup

```bash
python -m pip install -e ".[dev,dashboard]"
```

## CLI

Validate a file:

```bash
python -m fraud_detection validate --data insurance_data.csv
```

Train the default decision tree:

```bash
python -m fraud_detection train --data insurance_data.csv --output artifacts --model decision_tree
```

Compare the notebook model families:

```bash
python -m fraud_detection compare --data insurance_data.csv --output artifacts/model_comparison.csv
```

Score new claims:

```bash
python -m fraud_detection predict --model-path artifacts/model.joblib --data insurance_data.csv --output artifacts/predictions.csv
```

Supported `--model` values: `decision_tree`, `ada_boost`, `random_forest`, `voting`, `svc`, `knn`, `gradient_boost`, `sgb`.

## Python API

```python
import pandas as pd
from fraud_detection import FraudDetectionPipeline

claims = pd.read_csv("insurance_data.csv")
pipeline = FraudDetectionPipeline(model_name="decision_tree")
result = pipeline.fit(claims)
print(result.metrics)
pipeline.save("artifacts")

scored = pipeline.predict(claims.drop(columns=["fraud_reported"]))
```

## Tests

```bash
python -m pytest
```

## Dashboard

The Streamlit app uses the same package:

```bash
streamlit run Dashboard.py
```

## Project layout

- `detectFraud.ipynb`: original exploratory analysis
- `fraud_detection/`: production package
- `tests/`: unit and CLI tests
- `Dashboard.py`: interactive scoring UI
- `insurance_data.csv`: sample training data
