import pandas as pd
import pytest

from fraud_detection.schema import DataValidationError, require_valid_claims_frame, validate_claims_frame


def test_valid_training_frame_passes(claims_frame: pd.DataFrame) -> None:
    result = validate_claims_frame(claims_frame, require_target=True)
    assert result.is_valid
    assert result.errors == []


def test_missing_required_column_fails(claims_frame: pd.DataFrame) -> None:
    broken = claims_frame.drop(columns=["vehicle_claim"])
    result = validate_claims_frame(broken)
    assert not result.is_valid
    assert any("vehicle_claim" in error for error in result.errors)


def test_invalid_target_labels_fail(claims_frame: pd.DataFrame) -> None:
    broken = claims_frame.copy()
    broken.loc[0, "fraud_reported"] = "MAYBE"
    result = validate_claims_frame(broken)
    assert not result.is_valid
    assert any("fraud_reported" in error for error in result.errors)


def test_prediction_frame_does_not_require_target(unlabeled_claims: pd.DataFrame) -> None:
    result = validate_claims_frame(unlabeled_claims, require_target=False)
    assert result.is_valid


def test_single_claim_with_missing_categoricals_can_be_scored(unlabeled_claims: pd.DataFrame) -> None:
    single = unlabeled_claims.head(1).copy()
    single.loc[single.index[0], "collision_type"] = "?"
    single.loc[single.index[0], "property_damage"] = "?"
    single.loc[single.index[0], "police_report_available"] = "?"
    result = validate_claims_frame(single, require_target=False)
    assert result.is_valid
    assert result.warnings


def test_require_valid_raises(claims_frame: pd.DataFrame) -> None:
    with pytest.raises(DataValidationError):
        require_valid_claims_frame(claims_frame.drop(columns=["fraud_reported"]))


def test_non_numeric_claim_amount_fails(claims_frame: pd.DataFrame) -> None:
    broken = claims_frame.copy()
    broken["vehicle_claim"] = broken["vehicle_claim"].astype(object)
    broken.loc[0, "vehicle_claim"] = "high"
    result = validate_claims_frame(broken)
    assert not result.is_valid
    assert any("vehicle_claim" in error for error in result.errors)
