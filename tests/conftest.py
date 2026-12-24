from __future__ import annotations

import pandas as pd
import pytest


def _claim_row(index: int, fraud: str) -> dict[str, object]:
    fraud_flag = fraud == "Y"
    return {
        "months_as_customer": 12 + index,
        "age": 30 + (index % 20),
        "policy_number": 100000 + index,
        "policy_bind_date": "2014-01-01",
        "policy_state": "OH",
        "policy_csl": "250/500" if fraud_flag else "100/300",
        "policy_deductable": 1000,
        "policy_annual_premium": 1200.0 + index,
        "umbrella_limit": 0,
        "insured_zip": 466132,
        "insured_sex": "MALE" if index % 2 == 0 else "FEMALE",
        "insured_education_level": "MD",
        "insured_occupation": "sales",
        "insured_hobbies": "reading",
        "insured_relationship": "husband",
        "capital-gains": 1000 * index,
        "capital-loss": 0,
        "incident_date": "2015-01-01",
        "incident_type": "Single Vehicle Collision" if fraud_flag else "Vehicle Theft",
        "collision_type": "?" if index % 7 == 0 else ("Front Collision" if fraud_flag else "Rear Collision"),
        "incident_severity": "Major Damage" if fraud_flag else "Minor Damage",
        "authorities_contacted": "Police",
        "incident_state": "SC",
        "incident_city": "Columbus",
        "incident_location": "1 Main Street",
        "incident_hour_of_the_day": index % 24,
        "number_of_vehicles_involved": 1,
        "property_damage": "?" if index % 5 == 0 else ("YES" if fraud_flag else "NO"),
        "bodily_injuries": 1 if fraud_flag else 0,
        "witnesses": 2 if fraud_flag else 0,
        "police_report_available": "?" if index % 6 == 0 else "YES",
        "total_claim_amount": 50000 if fraud_flag else 8000,
        "injury_claim": 8000 if fraud_flag else 1000,
        "property_claim": 9000 if fraud_flag else 1200,
        "vehicle_claim": 33000 if fraud_flag else 5800,
        "auto_make": "Saab",
        "auto_model": "92x",
        "auto_year": 2004,
        "fraud_reported": fraud,
        "_c39": None,
    }


@pytest.fixture
def claims_frame() -> pd.DataFrame:
    rows = [_claim_row(i, "Y" if i % 3 == 0 else "N") for i in range(60)]
    return pd.DataFrame(rows)


@pytest.fixture
def unlabeled_claims(claims_frame: pd.DataFrame) -> pd.DataFrame:
    return claims_frame.drop(columns=["fraud_reported"])
