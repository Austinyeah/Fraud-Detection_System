"""End-to-end training, scoring, persistence, and comparison."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from fraud_detection.config import (
    DEFAULT_MODEL_NAME,
    DEFAULT_RANDOM_STATE,
    DEFAULT_TEST_SIZE,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    SUPPORTED_MODELS,
)
from fraud_detection.evaluate import compute_metrics
from fraud_detection.models import build_estimator
from fraud_detection.preprocess import (
    build_preprocessor,
    prepare_prediction_table,
    prepare_training_table,
)
from fraud_detection.schema import require_valid_claims_frame


@dataclass
class TrainingResult:
    """Artifacts produced by a training run."""

    model_name: str
    pipeline: Pipeline
    metrics: dict[str, Any]
    train_metrics: dict[str, Any]
    n_train: int
    n_test: int


class FraudDetectionPipeline:
    """Train, persist, and score insurance-claim fraud models.

    Inputs:
        Raw claim tables as CSV files or pandas DataFrames.

    Outputs:
        A fitted sklearn pipeline, evaluation metrics, and Y/N predictions.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        self.model_name = model_name
        self.pipeline: Pipeline | None = None
        self.metrics: dict[str, Any] | None = None

    def fit(
        self,
        frame: pd.DataFrame,
        *,
        test_size: float = DEFAULT_TEST_SIZE,
        random_state: int = DEFAULT_RANDOM_STATE,
    ) -> TrainingResult:
        """Validate, split, train, and evaluate on a held-out test set."""

        require_valid_claims_frame(frame, require_target=True)
        features, target = prepare_training_table(frame)
        x_train, x_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=test_size,
            random_state=random_state,
            stratify=target,
        )

        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", build_estimator(self.model_name)),
            ]
        )
        pipeline.fit(x_train, y_train)

        train_metrics = self._score_split(pipeline, x_train, y_train)
        test_metrics = self._score_split(pipeline, x_test, y_test)
        self.pipeline = pipeline
        self.metrics = {
            "model_name": self.model_name,
            "n_train": int(len(x_train)),
            "n_test": int(len(x_test)),
            "train": train_metrics,
            "test": test_metrics,
        }
        return TrainingResult(
            model_name=self.model_name,
            pipeline=pipeline,
            metrics=test_metrics,
            train_metrics=train_metrics,
            n_train=len(x_train),
            n_test=len(x_test),
        )

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Score claims and return Y/N labels plus fraud probability."""

        if self.pipeline is None:
            raise RuntimeError("Pipeline is not fitted. Call fit() or load() first.")
        require_valid_claims_frame(frame, require_target=False)
        features = prepare_prediction_table(frame)
        labels = self.pipeline.predict(features)
        output = pd.DataFrame(index=frame.index)
        output["fraud_prediction"] = [
            POSITIVE_LABEL if int(label) == 1 else NEGATIVE_LABEL for label in labels
        ]
        if hasattr(self.pipeline, "predict_proba"):
            output["fraud_probability"] = self.pipeline.predict_proba(features)[:, 1]
        return output

    def save(self, output_dir: str | Path) -> Path:
        """Write the fitted pipeline and metrics to ``output_dir``."""

        if self.pipeline is None or self.metrics is None:
            raise RuntimeError("Nothing to save. Train or load a pipeline first.")
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"model_name": self.model_name, "pipeline": self.pipeline, "metrics": self.metrics},
            path / "model.joblib",
        )
        (path / "metrics.json").write_text(json.dumps(self.metrics, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, model_path: str | Path) -> "FraudDetectionPipeline":
        """Load a pipeline previously written by ``save``."""

        payload = joblib.load(model_path)
        instance = cls(model_name=payload["model_name"])
        instance.pipeline = payload["pipeline"]
        instance.metrics = payload.get("metrics")
        return instance

    @staticmethod
    def _score_split(pipeline: Pipeline, features: pd.DataFrame, target: pd.Series) -> dict[str, Any]:
        predictions = pipeline.predict(features)
        probabilities = None
        if hasattr(pipeline, "predict_proba"):
            probabilities = pipeline.predict_proba(features)[:, 1]
        return compute_metrics(target.to_numpy(), predictions, probabilities)


def load_csv(path: str | Path) -> pd.DataFrame:
    """Read a claims CSV from disk."""

    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    return pd.read_csv(csv_path)


def train_from_csv(
    data_path: str | Path,
    output_dir: str | Path,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> TrainingResult:
    """Train from a CSV path and persist artifacts to ``output_dir``."""

    frame = load_csv(data_path)
    runner = FraudDetectionPipeline(model_name=model_name)
    result = runner.fit(frame, test_size=test_size, random_state=random_state)
    runner.save(output_dir)
    return result


def compare_models(
    frame: pd.DataFrame,
    *,
    model_names: tuple[str, ...] = SUPPORTED_MODELS,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> pd.DataFrame:
    """Train each supported model and return a test-metric comparison table."""

    rows: list[dict[str, Any]] = []
    for name in model_names:
        result = FraudDetectionPipeline(model_name=name).fit(
            frame, test_size=test_size, random_state=random_state
        )
        rows.append(
            {
                "model": name,
                "test_accuracy": result.metrics["accuracy"],
                "test_precision": result.metrics["precision"],
                "test_recall": result.metrics["recall"],
                "test_f1": result.metrics["f1"],
                "test_roc_auc": result.metrics.get("roc_auc"),
                "test_pr_auc": result.metrics.get("pr_auc"),
                "test_false_positive_rate": result.metrics.get("false_positive_rate"),
                "test_false_negative_rate": result.metrics.get("false_negative_rate"),
                "test_brier_score": result.metrics.get("brier_score"),
            }
        )
    return pd.DataFrame(rows).sort_values(by="test_f1", ascending=False).reset_index(drop=True)
