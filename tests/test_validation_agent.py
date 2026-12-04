
import json

import pytest

from agents.validation_agent.validation_agent import ValidationAgent
from config import Settings


@pytest.fixture
def validator(tmp_path):
    return ValidationAgent(report_path=tmp_path / "validation_report.json")


def valid_metrics():
    return {
        "accuracy": 0.9561,
        "precision_malignant": 0.9512,
        "recall_malignant": 0.9286,
        "f1_malignant": 0.9398
    }


def test_validation_accepts_valid_metrics(validator):
    assert validator.validate(valid_metrics()) is True


def test_validation_rejects_metrics_below_threshold(validator):
    metrics = valid_metrics()
    metrics["accuracy"] = 0.80

    assert validator.validate(metrics) is False


def test_validation_rejects_missing_metric(validator):
    metrics = valid_metrics()
    del metrics["accuracy"]

    assert validator.validate(metrics) is False


@pytest.mark.parametrize(
    "invalid_value",
    [-0.1, 1.1, float("nan"), float("inf"), "invalid", None]
)
def test_validation_rejects_invalid_values(validator, invalid_value):
    metrics = valid_metrics()
    metrics["accuracy"] = invalid_value

    assert validator.validate(metrics) is False


def test_validation_save_report_writes_json(validator):
    validator.validate(valid_metrics())
    assert validator.save_report() is True
    assert validator.report_path.is_file()

    payload = json.loads(validator.report_path.read_text(encoding="utf-8"))
    assert payload["status"] == "ACCEPTED"
    assert payload["accepted"] is True


def test_validation_uses_thresholds_from_settings(tmp_path):
    cfg = Settings(
        validation_report_path=tmp_path / "rep.json",
        validation_thresholds={
            "accuracy": 0.99,
            "precision_malignant": 0.90,
            "recall_malignant": 0.90,
            "f1_malignant": 0.90,
        },
    )
    agent = ValidationAgent(settings=cfg)
    assert agent.validate(valid_metrics()) is False

