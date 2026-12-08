
import json
from importlib import import_module
import sys
from types import ModuleType, SimpleNamespace

import pytest
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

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


def _trained_validation_model():
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data
    y = dataset.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=100, max_depth=5, random_state=42
    )
    model.fit(X_train, y_train)
    return model, X_test, y_test


def test_robustness_measures_predictions_probabilities_metrics_and_preserves_data(tmp_path):
    model, X_test, y_test = _trained_validation_model()
    original = X_test.copy(deep=True)
    validator = ValidationAgent(report_path=tmp_path / "validation.json")

    result = validator.robustness_check(
        dataset=X_test,
        model=model,
        X_validation=X_test,
        y_validation=y_test,
    )

    assert result["status"] in {"PASS", "FAIL"}
    assert result["original_dataset_unchanged"] is True
    assert X_test.equals(original)
    assert "baseline_vs_controlled" in result["prediction_stability"]
    assert "mae" in result["probability_comparison"]
    assert set(result["metrics"]) >= {"baseline", "controlled", "degradation"}
    assert set(result["metrics"]["baseline"]) == {
        "accuracy",
        "precision_malignant",
        "recall_malignant",
        "f1_malignant",
    }


def test_robustness_can_fail_configurable_threshold(tmp_path):
    model, X_test, y_test = _trained_validation_model()
    cfg = Settings(
        validation_report_path=tmp_path / "validation.json",
        robustness_thresholds={
            "prediction_agreement_min": 1.01,
            "probability_mae_max": 0.05,
            "metric_degradation_max": 0.05,
            "extreme_prediction_agreement_min": 0.90,
        },
    )
    validator = ValidationAgent(settings=cfg)

    result = validator.robustness_check(
        model=model,
        X_validation=X_test,
        y_validation=y_test,
    )

    assert result["status"] == "FAIL"
    assert result["checks"]["prediction_agreement"]["passed"] is False


def test_qa_report_integrates_robustness_and_quality_gate(tmp_path):
    model, X_test, y_test = _trained_validation_model()
    validator = ValidationAgent(report_path=tmp_path / "validation.json")
    metrics = valid_metrics()
    validator.validate(metrics)
    robustness = validator.robustness_check(
        model=model,
        X_validation=X_test,
        y_validation=y_test,
    )
    report = validator.build_qa_report(
        candidate_metrics=metrics,
        run_id="run-qa",
        robustness_result=robustness,
    )

    qa_path = tmp_path / "qa_report.json"
    assert qa_path.is_file()
    payload = json.loads(qa_path.read_text(encoding="utf-8"))
    assert payload["status"] in {"PASS", "FAIL"}
    assert payload["accepted"] is (payload["status"] == "PASS")
    assert payload["robustness"]["status"] in {"PASS", "FAIL", "NOT_TESTED"}


def test_validation_combines_metrics_and_robustness(tmp_path):
    cfg = Settings(validation_report_path=tmp_path / "validation.json")
    validator = ValidationAgent(settings=cfg)
    robust = {"status": "PASS"}
    assert validator.validate(valid_metrics(), robustness_result=robust) is True

    failed = {"status": "FAIL", "reason": "robustness failed"}
    assert validator.validate(valid_metrics(), robustness_result=failed) is False


def test_fairness_is_not_evaluated_without_trusted_groups(tmp_path):
    validator = ValidationAgent(report_path=tmp_path / "validation.json")

    result = validator.fairness_check()

    assert result["status"] == "NOT_EVALUATED"
    assert result["groups"] == []
    assert result["metrics_by_group"] == {}
    assert "caractéristiques médicales" in result["explanation"]


def test_drift_is_explicitly_not_tested_without_reference_data(tmp_path):
    validator = ValidationAgent(report_path=tmp_path / "validation.json")

    result = validator.drift_check(pd.DataFrame({"feature": [1.0, 2.0]}))

    assert result["status"] == "NOT_TESTED"
    assert result["reference_path"] is None


def test_drift_check_rejects_missing_reference_file(tmp_path):
    cfg = Settings(
        validation_report_path=tmp_path / "validation.json",
        drift_reference_data_path=tmp_path / "missing-reference.csv",
    )
    validator = ValidationAgent(settings=cfg)

    with pytest.raises(FileNotFoundError, match="Jeu de référence du drift introuvable"):
        validator.drift_check(pd.DataFrame({"feature": [1.0, 2.0]}))


def test_drift_check_uses_evidently_and_detects_shift(tmp_path):
    try:
        import_module("evidently")
    except ImportError as exc:
        pytest.skip(f"Evidently runtime dependency unavailable: {exc}")

    reference = pd.DataFrame({"feature": [0.0] * 100 + [1.0] * 100})
    current = pd.DataFrame({"feature": [100.0] * 100 + [101.0] * 100})
    reference_path = tmp_path / "reference.csv"
    reference.to_csv(reference_path, index=False)
    cfg = Settings(
        validation_report_path=tmp_path / "validation.json",
        drift_reference_data_path=reference_path,
        drift_share_threshold=0.25,
    )
    validator = ValidationAgent(settings=cfg)

    result = validator.drift_check(current)

    assert result["status"] == "FAIL"
    assert result["dataset_drift"] is True
    assert result["share_of_drifted_columns"] > 0.25


def test_drift_check_reads_evidently_snapshot_metrics(tmp_path, monkeypatch):
    reference_path = tmp_path / "reference.csv"
    pd.DataFrame({"feature": [0.0, 1.0]}).to_csv(reference_path, index=False)
    cfg = Settings(
        validation_report_path=tmp_path / "validation.json",
        drift_reference_data_path=reference_path,
        drift_share_threshold=0.25,
    )
    validator = ValidationAgent(settings=cfg)
    calls = {}

    class FakeReport:
        def __init__(self, metrics):
            calls["metric"] = metrics[0]

        def run(self, current_data, reference_data):
            calls["current_data"] = current_data
            calls["reference_data"] = reference_data
            return SimpleNamespace(
                dict=lambda: {
                    "metrics": [
                        {
                            "id": "414750e39ed16b64cf4d122526b6e68f",
                            "metric_name": "DriftedColumnsCount(drift_share=0.25)",
                            "config": {
                                "type": "evidently:metric_v2:DriftedColumnsCount",
                                "drift_share": 0.25,
                            },
                            "value": {"count": 1, "share": 1.0},
                        }
                    ]
                }
            )

    class FakeDataDriftPreset:
        def __init__(self, drift_share):
            self.drift_share = drift_share

    evidently_module = ModuleType("evidently")
    evidently_module.Report = FakeReport
    presets_module = ModuleType("evidently.presets")
    presets_module.DataDriftPreset = FakeDataDriftPreset
    evidently_module.presets = presets_module
    monkeypatch.setitem(sys.modules, "evidently", evidently_module)
    monkeypatch.setitem(sys.modules, "evidently.presets", presets_module)

    current = pd.DataFrame({"feature": [100.0, 101.0]})
    result = validator.drift_check(current)

    assert result["status"] == "FAIL"
    assert result["dataset_drift"] is True
    assert calls["metric"].drift_share == 0.25
    assert calls["current_data"] is current
    assert calls["reference_data"]["feature"].tolist() == [0.0, 1.0]


def test_quality_gate_requests_review_when_required_drift_is_unavailable(tmp_path):
    cfg = Settings(
        validation_report_path=tmp_path / "validation.json",
        drift_required=True,
    )
    validator = ValidationAgent(settings=cfg)
    validator.validate(valid_metrics(), robustness_result={"status": "PASS"})

    report = validator.build_qa_report(
        candidate_metrics=valid_metrics(),
        run_id="run-drift-review",
        robustness_result={"status": "PASS"},
    )

    assert report["status"] == "REVIEW"
    assert report["drift"]["status"] == "NOT_TESTED"
    assert report["accepted"] is False


def test_fairness_metricframe_passes_when_groups_have_matching_metrics(tmp_path):
    cfg = Settings(
        validation_report_path=tmp_path / "validation.json",
        fairness_min_group_size=4,
        fairness_demographic_parity_max=0.1,
        fairness_equalized_odds_max=0.1,
    )
    validator = ValidationAgent(settings=cfg)
    y_true = [0, 1] * 8
    y_pred = list(y_true)
    groups = ["group-a"] * 8 + ["group-b"] * 8

    result = validator.fairness_check(
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=groups,
        sensitive_feature_name="test_group",
    )

    assert result["status"] == "PASS"
    assert result["sensitive_feature"] == "test_group"
    assert result["metrics_by_group"]["group-a"]["sample_count"] == 8
    assert result["disparity_metrics"]["demographic_parity_difference"] == 0


def test_fairness_fails_when_disparity_exceeds_threshold(tmp_path):
    cfg = Settings(
        validation_report_path=tmp_path / "validation.json",
        fairness_min_group_size=4,
        fairness_demographic_parity_max=0.1,
        fairness_equalized_odds_max=0.1,
    )
    validator = ValidationAgent(settings=cfg)
    y_true = [0, 1] * 8
    y_pred = list(y_true[:8]) + [0] * 8
    groups = ["group-a"] * 8 + ["group-b"] * 8

    result = validator.fairness_check(y_true, y_pred, groups, "test_group")

    assert result["status"] == "FAIL"
    assert result["disparity_metrics"]["equalized_odds_difference"] > 0.1


def test_fairness_requests_review_for_small_groups(tmp_path):
    cfg = Settings(
        validation_report_path=tmp_path / "validation.json",
        fairness_min_group_size=3,
    )
    validator = ValidationAgent(settings=cfg)

    result = validator.fairness_check(
        y_true=[0, 1, 0],
        y_pred=[0, 1, 0],
        sensitive_features=["a", "a", "b"],
        sensitive_feature_name="test_group",
    )

    assert result["status"] == "REVIEW"
    assert result["metrics_by_group"] == {}


def test_quality_gate_review_when_fairness_is_mandatory_but_unavailable(tmp_path):
    cfg = Settings(
        validation_report_path=tmp_path / "validation.json",
        fairness_required=True,
    )
    validator = ValidationAgent(settings=cfg)
    validator.validate(valid_metrics(), robustness_result={"status": "PASS"})

    report = validator.build_qa_report(
        candidate_metrics=valid_metrics(),
        run_id="run-review",
        robustness_result={"status": "PASS"},
    )

    assert report["status"] == "REVIEW"
    assert report["accepted"] is False
    assert report["fairness"]["status"] == "NOT_EVALUATED"
    assert (tmp_path / "runs" / "run-review" / "qa_report.json").is_file()


@pytest.mark.parametrize(
    ("fairness_status", "expected_gate"),
    [("FAIL", "FAIL"), ("REVIEW", "REVIEW")],
)
def test_quality_gate_preserves_fairness_failure_and_review(
    tmp_path,
    fairness_status,
    expected_gate,
):
    validator = ValidationAgent(report_path=tmp_path / "validation.json")
    validator.validate(valid_metrics(), robustness_result={"status": "PASS"})

    report = validator.build_qa_report(
        candidate_metrics=valid_metrics(),
        run_id=f"run-{fairness_status.lower()}",
        robustness_result={"status": "PASS"},
        fairness_result={
            "status": fairness_status,
            "evaluation_method": "Fairlearn MetricFrame",
            "sensitive_feature": "test_only",
            "groups": [],
            "metrics_by_group": {},
            "disparity_metrics": {},
            "thresholds": {},
            "warnings": [],
            "explanation": "Test QA.",
        },
    )

    assert report["quality_gate"]["status"] == expected_gate
    assert report["accepted"] is False

