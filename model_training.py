"""Compatibility wrappers around the production training pipeline."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from sklearn.metrics import auc, roc_curve
import matplotlib.pyplot as plt

from fraud_detection.pipeline import FraudDetectionPipeline


def train_and_predict(X, y):
    frame = X.copy()
    frame["fraud_reported"] = pd.Series(y).map({1: "Y", 0: "N", "Y": "Y", "N": "N"}).to_numpy()
    runner = FraudDetectionPipeline(model_name="decision_tree")
    result = runner.fit(frame)
    predictions = runner.predict(frame.drop(columns=["fraud_reported"]))
    y_pred = predictions["fraud_prediction"].map({"Y": 1, "N": 0}).to_numpy()
    return (
        result.train_metrics["accuracy"],
        result.metrics["accuracy"],
        result.metrics["confusion_matrix"],
        result.metrics["classification_report"],
        X,
        y,
        y_pred,
        runner.pipeline,
        list(X.columns),
        runner.pipeline,
    )


def plot_roc_curve(y_test, y_pred_prob):
    fpr, tpr, _ = roc_curve(y_test, y_pred_prob[:, 1], pos_label=1)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, color="darkorange", lw=2, label="ROC curve (area = %0.2f)" % roc_auc)
    ax.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Receiver Operating Characteristic")
    ax.legend(loc="lower right")
    st.pyplot(fig)
