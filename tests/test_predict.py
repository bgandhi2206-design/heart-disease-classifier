"""Tests for patient inference output structure and bound validation."""

from __future__ import annotations

import pytest

from predict import predict_patient, validate_patient_inputs
from src.config import CLASS_LABELS


def test_predict_patient_output_shape_and_valid_labels() -> None:
    """Verify predict_patient returns valid predictions, five model votes, and disclaimers."""
    result = predict_patient(age=54, chol=240, trestbps=130, cp=3)

    expected_keys = {
        "input",
        "predicted_label",
        "predicted_class",
        "probability",
        "best_model",
        "agreement",
        "model_votes",
        "summary",
        "explanation",
        "warnings",
        "disclaimer",
    }
    assert expected_keys.issubset(result.keys())
    assert result["predicted_label"] in (0, 1)
    assert result["predicted_class"] == CLASS_LABELS[result["predicted_label"]]
    assert 0.0 <= result["probability"] <= 1.0

    votes = result["model_votes"]
    assert len(votes) == 5
    for vote in votes:
        assert vote["predicted_label"] in (0, 1)
        assert vote["predicted_class"] == CLASS_LABELS[vote["predicted_label"]]
        assert 0.0 <= vote["probability"] <= 1.0

    expected_agree = sum(
        1 for vote in votes if vote["predicted_label"] == result["predicted_label"]
    )
    assert result["agreement"]["total_models"] == 5
    assert result["agreement"]["agree_count"] == expected_agree
    assert "not a medical diagnosis" in result["disclaimer"].lower()


@pytest.mark.parametrize(
    ("age", "chol", "trestbps", "cp"),
    [
        (0, 240, 130, 3),
        (125, 240, 130, 3),
        (54, 0, 130, 3),
        (54, 1005, 130, 3),
        (54, 240, 0, 3),
        (54, 240, 310, 3),
        (54, 240, 130, 0),
        (54, 240, 130, 5),
    ],
)
def test_validate_patient_inputs_rejects_invalid_bounds(
    age: float,
    chol: float,
    trestbps: float,
    cp: int,
) -> None:
    """Verify hard physiological bounds raise ValueError."""
    with pytest.raises(ValueError):
        validate_patient_inputs(age=age, chol=chol, trestbps=trestbps, cp=cp)


def test_validate_patient_inputs_returns_advisories() -> None:
    """Verify high blood pressure triggers a gentle advisory note without failing."""
    warnings = validate_patient_inputs(age=63, chol=285, trestbps=175, cp=4)
    assert len(warnings) == 1
    assert "blood pressure" in warnings[0].lower()
