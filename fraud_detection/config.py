"""Shared constants taken from the exploratory notebook."""

from __future__ import annotations

TARGET_COLUMN = "fraud_reported"
POSITIVE_LABEL = "Y"
NEGATIVE_LABEL = "N"
MISSING_SENTINELS = ("?", "", "NA", "N/A", "null", "None")

# High-cardinality identifiers and free-text fields dropped in the notebook.
DROP_COLUMNS = (
    "policy_number",
    "policy_bind_date",
    "policy_state",
    "insured_zip",
    "incident_location",
    "incident_date",
    "incident_state",
    "incident_city",
    "insured_hobbies",
    "auto_make",
    "auto_model",
    "auto_year",
    "_c39",
)

# Dropped after the notebook correlation review.
CORRELATED_DROP_COLUMNS = ("age", "total_claim_amount")

MODE_IMPUTE_COLUMNS = (
    "collision_type",
    "property_damage",
    "police_report_available",
)

REQUIRED_TRAINING_COLUMNS = (
    "months_as_customer",
    "policy_csl",
    "policy_deductable",
    "policy_annual_premium",
    "umbrella_limit",
    "insured_sex",
    "insured_education_level",
    "insured_occupation",
    "insured_relationship",
    "capital-gains",
    "capital-loss",
    "incident_type",
    "collision_type",
    "incident_severity",
    "authorities_contacted",
    "incident_hour_of_the_day",
    "number_of_vehicles_involved",
    "property_damage",
    "bodily_injuries",
    "witnesses",
    "police_report_available",
    "injury_claim",
    "property_claim",
    "vehicle_claim",
    TARGET_COLUMN,
)

NUMERIC_COLUMNS = (
    "months_as_customer",
    "policy_deductable",
    "policy_annual_premium",
    "umbrella_limit",
    "capital-gains",
    "capital-loss",
    "incident_hour_of_the_day",
    "number_of_vehicles_involved",
    "bodily_injuries",
    "witnesses",
    "injury_claim",
    "property_claim",
    "vehicle_claim",
)

CATEGORICAL_COLUMNS = (
    "policy_csl",
    "insured_sex",
    "insured_education_level",
    "insured_occupation",
    "insured_relationship",
    "incident_type",
    "collision_type",
    "incident_severity",
    "authorities_contacted",
    "property_damage",
    "police_report_available",
)

DEFAULT_TEST_SIZE = 0.2
DEFAULT_RANDOM_STATE = 42
DEFAULT_MODEL_NAME = "decision_tree"

# Best parameters found by the notebook grid searches.
DECISION_TREE_PARAMS = {
    "criterion": "gini",
    "max_depth": 3,
    "min_samples_leaf": 4,
    "min_samples_split": 2,
    "random_state": DEFAULT_RANDOM_STATE,
}
RANDOM_FOREST_PARAMS = {
    "criterion": "entropy",
    "max_depth": 15,
    "max_features": "sqrt",
    "min_samples_leaf": 1,
    "min_samples_split": 3,
    "n_estimators": 140,
    "random_state": DEFAULT_RANDOM_STATE,
}
ADABOOST_PARAMS = {
    "n_estimators": 120,
    "learning_rate": 0.01,
    "random_state": DEFAULT_RANDOM_STATE,
}
GRADIENT_BOOST_PARAMS = {"random_state": DEFAULT_RANDOM_STATE}
SGB_PARAMS = {
    "subsample": 0.90,
    "max_features": 0.70,
    "n_estimators": 100,
    "max_depth": 3,
    "learning_rate": 0.1,
    "random_state": DEFAULT_RANDOM_STATE,
}
KNN_PARAMS = {"n_neighbors": 30}
SVC_PARAMS = {"random_state": DEFAULT_RANDOM_STATE}

SUPPORTED_MODELS = (
    "decision_tree",
    "ada_boost",
    "random_forest",
    "voting",
    "svc",
    "knn",
    "gradient_boost",
    "sgb",
    "logistic_regression",
)
