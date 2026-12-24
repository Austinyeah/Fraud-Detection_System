import pandas as pd

from fraud_detection.config import DROP_COLUMNS, TARGET_COLUMN
from fraud_detection.preprocess import (
    encode_target,
    prepare_prediction_table,
    prepare_training_table,
    replace_missing_sentinels,
)


def test_question_marks_become_missing(claims_frame: pd.DataFrame) -> None:
    cleaned = replace_missing_sentinels(claims_frame)
    assert cleaned["collision_type"].isna().any()
    assert "?" not in set(cleaned["collision_type"].dropna().astype(str))


def test_training_table_drops_identifiers_and_target(claims_frame: pd.DataFrame) -> None:
    features, target = prepare_training_table(claims_frame)
    for column in DROP_COLUMNS:
        assert column not in features.columns
    assert "age" not in features.columns
    assert "total_claim_amount" not in features.columns
    assert TARGET_COLUMN not in features.columns
    assert set(target.unique()) <= {0, 1}
    assert len(features) == len(claims_frame)


def test_preprocess_does_not_mutate_input(claims_frame: pd.DataFrame) -> None:
    original = claims_frame.copy()
    prepare_training_table(claims_frame)
    pd.testing.assert_frame_equal(claims_frame, original)


def test_prediction_table_allows_missing_target(unlabeled_claims: pd.DataFrame) -> None:
    features = prepare_prediction_table(unlabeled_claims)
    assert TARGET_COLUMN not in features.columns
    assert "vehicle_claim" in features.columns


def test_encode_target_maps_labels() -> None:
    encoded = encode_target(pd.Series(["Y", "n", " Y "]))
    assert encoded.tolist() == [1, 0, 1]
