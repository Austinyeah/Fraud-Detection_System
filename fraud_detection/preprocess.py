"""Leakage-safe cleaning and feature preparation."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fraud_detection.config import (
    CATEGORICAL_COLUMNS,
    CORRELATED_DROP_COLUMNS,
    DROP_COLUMNS,
    MISSING_SENTINELS,
    MODE_IMPUTE_COLUMNS,
    NEGATIVE_LABEL,
    NUMERIC_COLUMNS,
    POSITIVE_LABEL,
    TARGET_COLUMN,
)


def replace_missing_sentinels(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with notebook missing-value markers converted to NA."""

    cleaned = frame.copy()
    cleaned = cleaned.replace(list(MISSING_SENTINELS), pd.NA)
    return cleaned


def select_model_columns(frame: pd.DataFrame, *, require_target: bool = True) -> pd.DataFrame:
    """Keep modeling columns and drop identifiers plus correlated fields."""

    cleaned = replace_missing_sentinels(frame)
    drop = [column for column in (*DROP_COLUMNS, *CORRELATED_DROP_COLUMNS) if column in cleaned.columns]
    cleaned = cleaned.drop(columns=drop)
    keep = list(NUMERIC_COLUMNS) + list(CATEGORICAL_COLUMNS)
    if require_target:
        keep.append(TARGET_COLUMN)
    missing = [column for column in keep if column not in cleaned.columns]
    if missing:
        raise KeyError("Missing modeling columns after cleaning: " + ", ".join(missing))
    return cleaned.loc[:, keep]


def encode_target(labels: pd.Series) -> pd.Series:
    """Map ``Y``/``N`` fraud labels to ``1``/``0``."""

    normalized = labels.astype(str).str.strip().str.upper()
    mapped = normalized.map({POSITIVE_LABEL: 1, NEGATIVE_LABEL: 0})
    if mapped.isna().any():
        raise ValueError("Target column contains values other than 'Y' or 'N'.")
    return mapped.astype(int)


def split_features_and_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return model features and a binary target from a cleaned training table."""

    features = frame.drop(columns=[TARGET_COLUMN])
    target = encode_target(frame[TARGET_COLUMN])
    return features, target


def coerce_feature_types(features: pd.DataFrame) -> pd.DataFrame:
    """Coerce numeric columns and keep categoricals as strings."""

    typed = features.copy()
    for column in NUMERIC_COLUMNS:
        typed[column] = pd.to_numeric(typed[column], errors="coerce")
    for column in CATEGORICAL_COLUMNS:
        values = typed[column].astype("object")
        typed[column] = values.where(pd.notna(values), np.nan)
    return typed


def build_preprocessor() -> ColumnTransformer:
    """Create the numeric/categorical transformer used by every model.

    Numeric fields are median-imputed and standardized. Categorical fields are
    mode-imputed and one-hot encoded. Fitting happens on training data only.
    """

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, list(NUMERIC_COLUMNS)),
            ("cat", categorical_pipeline, list(CATEGORICAL_COLUMNS)),
        ]
    )


def prepare_training_table(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Clean a raw training table and return typed features plus labels."""

    selected = select_model_columns(frame, require_target=True)
    features, target = split_features_and_target(selected)
    return coerce_feature_types(features), target


def prepare_prediction_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Clean a raw scoring table and return typed model features."""

    selected = select_model_columns(frame, require_target=TARGET_COLUMN in frame.columns)
    if TARGET_COLUMN in selected.columns:
        selected = selected.drop(columns=[TARGET_COLUMN])
    return coerce_feature_types(selected)


def mode_impute_preview(frame: pd.DataFrame, columns: Iterable[str] = MODE_IMPUTE_COLUMNS) -> pd.DataFrame:
    """Notebook-style mode fill used only for exploratory summaries."""

    preview = replace_missing_sentinels(frame)
    for column in columns:
        if column in preview.columns and preview[column].notna().any():
            preview[column] = preview[column].fillna(preview[column].mode(dropna=True).iloc[0])
    return preview
