"""Compatibility wrappers around the production preprocessing package."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from fraud_detection.preprocess import prepare_training_table
from fraud_detection.schema import validate_claims_frame


def validate_data(data: pd.DataFrame):
    result = validate_claims_frame(data, require_target=True)
    if result.is_valid:
        return True, None
    return False, "; ".join(result.errors)


def preprocess_data(data: pd.DataFrame) -> pd.DataFrame:
    features, target = prepare_training_table(data)
    cleaned = features.copy()
    cleaned["fraud_reported"] = target.map({1: "Y", 0: "N"}).to_numpy()
    return cleaned


def feature_engineering(data: pd.DataFrame):
    features = data.drop(columns=["fraud_reported"])
    target = data["fraud_reported"].map({"Y": 1, "N": 0})
    return features, target


def display_data_distribution(data: pd.DataFrame) -> None:
    st.write("### Data Distribution")
    st.write(data.describe())
