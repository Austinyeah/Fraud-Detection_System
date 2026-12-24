import pandas as pd
import streamlit as st

from data_requirement import display_data_requirements
from data_visualization import visualize_data
from fraud_detection.config import DEFAULT_MODEL_NAME, SUPPORTED_MODELS
from fraud_detection.pipeline import FraudDetectionPipeline
from fraud_detection.schema import validate_claims_frame

st.title("Fraud Detection Dashboard")
st.write("Upload a labeled claims CSV to train and score the production pipeline.")

display_data_requirements()

model_name = st.sidebar.selectbox("Model", SUPPORTED_MODELS, index=SUPPORTED_MODELS.index(DEFAULT_MODEL_NAME))
uploaded_file = st.file_uploader("Upload your dataset (CSV)", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    validation = validate_claims_frame(data, require_target=True)
    for warning in validation.warnings:
        st.warning(warning)
    if not validation.is_valid:
        st.error("Data validation failed: " + "; ".join(validation.errors))
    else:
        pipeline = FraudDetectionPipeline(model_name=model_name)
        result = pipeline.fit(data)
        predictions = pipeline.predict(data.drop(columns=["fraud_reported"]))

        st.write("### Hold-out metrics")
        st.write(
            {
                "accuracy": result.metrics["accuracy"],
                "precision": result.metrics["precision"],
                "recall": result.metrics["recall"],
                "f1": result.metrics["f1"],
                "roc_auc": result.metrics.get("roc_auc"),
            }
        )
        st.write("Confusion Matrix:")
        st.write(result.metrics["confusion_matrix"])
        st.write("Classification Report:")
        st.text(result.metrics["classification_report"])

        flagged = data.loc[predictions["fraud_prediction"] == "Y"]
        st.write(f"Number of records flagged as fraud: {len(flagged)}")
        st.write(flagged)

        st.write("### Dataset Preview")
        st.write(data.head())
        visualize_data(data)
