"""Input validation for insurance-claim tables."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import pandas as pd

from fraud_detection.config import (
    CATEGORICAL_COLUMNS,
    MISSING_SENTINELS,
    NEGATIVE_LABEL,
    NUMERIC_COLUMNS,
    POSITIVE_LABEL,
    REQUIRED_TRAINING_COLUMNS,
    TARGET_COLUMN,
)


class DataValidationError(ValueError):
    """Raised when an input table cannot be used for training or prediction."""


@dataclass
class ValidationResult:
    """Outcome of schema checks.

    Attributes:
        is_valid: True when no blocking issues were found.
        errors: Blocking problems that must be fixed before modeling.
        warnings: Non-blocking issues such as extra unused columns.
    """

    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _missing_columns(frame: pd.DataFrame, required: Iterable[str]) -> list[str]:
    return [column for column in required if column not in frame.columns]


def validate_claims_frame(
    frame: pd.DataFrame,
    *,
    require_target: bool = True,
) -> ValidationResult:
    """Validate a claims table before training or scoring.

    Args:
        frame: Raw claims table. Values equal to ``?`` are treated as missing.
        require_target: When True, ``fraud_reported`` must be present and limited
            to ``Y``/``N``. Set False for unlabeled prediction inputs.

    Returns:
        ValidationResult describing blocking errors and warnings.
    """

    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(frame, pd.DataFrame):
        return ValidationResult(False, ["Input must be a pandas DataFrame."])
    if frame.empty:
        errors.append("Input table is empty.")

    required = list(REQUIRED_TRAINING_COLUMNS)
    if not require_target:
        required = [column for column in required if column != TARGET_COLUMN]

    missing = _missing_columns(frame, required)
    if missing:
        errors.append("Missing required columns: " + ", ".join(missing))

    extra = [column for column in frame.columns if column not in REQUIRED_TRAINING_COLUMNS]
    if extra:
        warnings.append(
            "Unused columns will be ignored: " + ", ".join(sorted(extra)[:12])
            + ("..." if len(extra) > 12 else "")
        )

    working = frame.copy()
    working = working.replace(list(MISSING_SENTINELS), pd.NA)

    for column in NUMERIC_COLUMNS:
        if column not in working.columns:
            continue
        coerced = pd.to_numeric(working[column], errors="coerce")
        invalid = coerced.isna() & working[column].notna()
        if bool(invalid.any()):
            errors.append(f"Column '{column}' contains non-numeric values.")
        if column == "months_as_customer" and bool((coerced.dropna() < 0).any()):
            errors.append("Column 'months_as_customer' contains negative values.")

    for column in CATEGORICAL_COLUMNS:
        if column not in working.columns:
            continue
        if working[column].dropna().empty:
            message = f"Column '{column}' has no usable values."
            if require_target:
                errors.append(message)
            else:
                warnings.append(message)

    if require_target and TARGET_COLUMN in working.columns:
        labels = working[TARGET_COLUMN].dropna().astype(str).str.strip().str.upper()
        unexpected = sorted(set(labels) - {POSITIVE_LABEL, NEGATIVE_LABEL})
        if unexpected:
            errors.append(
                "Column 'fraud_reported' must contain only 'Y' or 'N'. "
                f"Found: {', '.join(unexpected)}"
            )
        if labels.empty:
            errors.append("Column 'fraud_reported' has no labels.")
        elif labels.nunique() < 2:
            errors.append("Training data must include both fraud and non-fraud labels.")

    return ValidationResult(is_valid=not errors, errors=errors, warnings=warnings)


def require_valid_claims_frame(frame: pd.DataFrame, *, require_target: bool = True) -> ValidationResult:
    """Validate ``frame`` and raise ``DataValidationError`` on blocking issues."""

    result = validate_claims_frame(frame, require_target=require_target)
    if not result.is_valid:
        raise DataValidationError("; ".join(result.errors))
    return result
