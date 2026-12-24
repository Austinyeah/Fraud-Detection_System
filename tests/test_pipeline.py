from pathlib import Path

import pandas as pd
import pytest

from fraud_detection.cli import main
from fraud_detection.pipeline import FraudDetectionPipeline, compare_models, train_from_csv
from fraud_detection.schema import DataValidationError


def test_fit_predict_and_round_trip(claims_frame: pd.DataFrame, tmp_path: Path) -> None:
    runner = FraudDetectionPipeline(model_name="decision_tree")
    result = runner.fit(claims_frame)
    assert 0.0 <= result.metrics["accuracy"] <= 1.0
    assert result.n_train + result.n_test == len(claims_frame)

    predictions = runner.predict(claims_frame.drop(columns=["fraud_reported"]))
    assert list(predictions.columns) == ["fraud_prediction", "fraud_probability"]
    assert set(predictions["fraud_prediction"]) <= {"Y", "N"}

    runner.save(tmp_path)
    loaded = FraudDetectionPipeline.load(tmp_path / "model.joblib")
    reloaded = loaded.predict(claims_frame.drop(columns=["fraud_reported"]))
    pd.testing.assert_frame_equal(predictions, reloaded)


def test_unknown_category_does_not_crash(claims_frame: pd.DataFrame) -> None:
    runner = FraudDetectionPipeline(model_name="decision_tree")
    runner.fit(claims_frame)
    scoring = claims_frame.drop(columns=["fraud_reported"]).copy()
    scoring.loc[0, "incident_severity"] = "Catastrophic Damage"
    predictions = runner.predict(scoring)
    assert len(predictions) == len(scoring)


def test_invalid_training_data_raises(claims_frame: pd.DataFrame) -> None:
    runner = FraudDetectionPipeline()
    with pytest.raises(DataValidationError):
        runner.fit(claims_frame.drop(columns=["injury_claim"]))


def test_compare_models_returns_ranked_table(claims_frame: pd.DataFrame) -> None:
    comparison = compare_models(claims_frame, model_names=("decision_tree", "random_forest"))
    assert list(comparison["model"])
    assert comparison["test_f1"].is_monotonic_decreasing


def test_cli_train_and_predict(claims_frame: pd.DataFrame, tmp_path: Path) -> None:
    data_path = tmp_path / "claims.csv"
    claims_frame.to_csv(data_path, index=False)
    artifacts = tmp_path / "artifacts"
    predictions = tmp_path / "predictions.csv"

    assert main(["validate", "--data", str(data_path)]) == 0
    assert main(["train", "--data", str(data_path), "--output", str(artifacts), "--model", "decision_tree"]) == 0
    assert (artifacts / "model.joblib").exists()
    assert (artifacts / "metrics.json").exists()
    assert (
        main(
            [
                "predict",
                "--model-path",
                str(artifacts / "model.joblib"),
                "--data",
                str(data_path),
                "--output",
                str(predictions),
            ]
        )
        == 0
    )
    scored = pd.read_csv(predictions)
    assert len(scored) == len(claims_frame)
    assert set(scored["fraud_prediction"]) <= {"Y", "N"}


def test_train_from_csv_writes_metrics(claims_frame: pd.DataFrame, tmp_path: Path) -> None:
    data_path = tmp_path / "claims.csv"
    claims_frame.to_csv(data_path, index=False)
    result = train_from_csv(data_path, tmp_path / "out", model_name="ada_boost")
    assert result.model_name == "ada_boost"
    assert (tmp_path / "out" / "metrics.json").exists()
