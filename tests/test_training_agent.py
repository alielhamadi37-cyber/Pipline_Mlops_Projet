from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
from sklearn.datasets import load_breast_cancer

import agents.training_agent.training_agent as training_module
from agents.training_agent.training_agent import TrainingAgent
from config import Settings


def _make_dataset(csv_path):
    dataset = load_breast_cancer(as_frame=True)
    df = dataset.frame.copy()
    df["diagnosis"] = df["target"].map({0: "malignant", 1: "benign"})
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)


def _settings_for_tmp(tmp_path):
    return Settings(
        cleaned_data_path=tmp_path / "data" / "cleaned.csv",
        models_dir=tmp_path / "models",
        model_local_path=tmp_path / "models" / "rf.joblib",
        reports_dir=tmp_path / "reports",
        validation_report_path=tmp_path / "reports" / "validation_report.json",
        mlflow_tracking_uri="http://127.0.0.1:5000",
        mlflow_experiment_name="Test_Exp",
        mlflow_model_name="TestModel",
        mlflow_model_alias="champion",
    )


def test_training_agent_end_to_end_without_mlflow_server(tmp_path, monkeypatch):
    cfg = _settings_for_tmp(tmp_path)
    _make_dataset(cfg.cleaned_data_path)

    agent = TrainingAgent(settings=cfg)

    assert agent.load_dataset() is True
    assert agent.prepare_data() is True
    assert agent.split_data() is True
    assert agent.train_model() is True
    assert agent.evaluate_model() is True
    assert agent.save_model() is True

    assert cfg.model_local_path.is_file()
    assert agent.report_path.is_file()
    assert agent.confusion_matrix_path.is_file()

    for key in ["accuracy", "precision_malignant", "recall_malignant", "f1_malignant"]:
        assert key in agent.metrics
        assert 0.9 <= agent.metrics[key] <= 1.0

    # Simuler MLflow + Model Registry
    cfg.validation_report_path.write_text('{"status": "ACCEPTED"}', encoding="utf-8")

    fake_mlflow = MagicMock()
    fake_run = SimpleNamespace(info=SimpleNamespace(run_id="mlflow-run-123"))
    fake_mlflow.start_run.return_value.__enter__.return_value = fake_run
    fake_mlflow.sklearn.log_model.return_value = SimpleNamespace(
        registered_model_version="3"
    )
    fake_client = MagicMock()
    fake_mlflow.MlflowClient.return_value = fake_client

    monkeypatch.setattr(training_module, "mlflow", fake_mlflow)

    assert (
        agent.log_to_mlflow(
            pipeline_run_id="pipe-1",
            validation_report_path=cfg.validation_report_path,
        )
        is True
    )

    fake_mlflow.set_tracking_uri.assert_called_once_with("http://127.0.0.1:5000")
    fake_mlflow.set_experiment.assert_called_once_with("Test_Exp")
    fake_mlflow.log_metrics.assert_called_once_with(agent.metrics)
    fake_mlflow.sklearn.log_model.assert_called_once()
    fake_client.set_registered_model_alias.assert_called_once_with(
        name="TestModel",
        alias="champion",
        version="3",
    )


def test_training_agent_prepare_data_fails_when_columns_missing(tmp_path):
    cfg = _settings_for_tmp(tmp_path)
    cfg.cleaned_data_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"f1": [1.0, 2.0]}).to_csv(cfg.cleaned_data_path, index=False)

    agent = TrainingAgent(settings=cfg)
    assert agent.load_dataset() is True
    assert agent.prepare_data() is False


def test_training_agent_load_dataset_missing_file(tmp_path):
    cfg = _settings_for_tmp(tmp_path)
    agent = TrainingAgent(settings=cfg)
    assert agent.load_dataset() is False


def test_training_agent_retries_mlflow_operation(tmp_path, monkeypatch):
    agent = TrainingAgent(settings=_settings_for_tmp(tmp_path))
    attempts = {"count": 0}

    def flaky_operation():
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise RuntimeError("RemoteDisconnected")
        return "success"

    monkeypatch.setattr(training_module.time, "sleep", lambda _seconds: None)

    result = agent._retry_mlflow_operation(
        "téléversement test",
        flaky_operation,
    )

    assert result == "success"
    assert attempts["count"] == 3
