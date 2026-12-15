import json
import shutil
from unittest.mock import MagicMock

from sklearn.datasets import load_breast_cancer

import orchestration.orchestrator as orch_module
from config import Settings
from orchestration.orchestrator import Orchestrator


def _write_raw_breast_cancer(path):
    dataset = load_breast_cancer(as_frame=True)
    df = dataset.frame.copy()
    df["diagnosis"] = df["target"].map({0: "malignant", 1: "benign"})
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _tmp_settings(tmp_path):
    return Settings(
        raw_data_path=tmp_path / "data" / "raw" / "breast_cancer_downloaded.csv",
        cleaned_data_path=tmp_path / "data" / "processed" / "breast_cancer_cleaned.csv",
        quality_report_path=tmp_path / "data" / "processed" / "quality_report.json",
        manifest_dir=tmp_path / "data" / "processed",
        verification_path=tmp_path / "data" / "processed" / "verification" / "verified.csv",
        models_dir=tmp_path / "models",
        model_local_path=tmp_path / "models" / "random_forest.joblib",
        reports_dir=tmp_path / "reports",
        validation_report_path=tmp_path / "reports" / "validation_report.json",
        human_approval_required=False,
    )


def test_orchestrator_full_run_success(tmp_path, monkeypatch):
    cfg = _tmp_settings(tmp_path)
    source_fixture = tmp_path / "remote_bucket" / "breast_cancer.csv"
    _write_raw_breast_cancer(source_fixture)

    uploaded_objects = {}

    fake_data_agent = MagicMock()
    fake_data_agent.test_connection.return_value = True

    def fake_download(name, destination):
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_fixture, destination)
        return True

    def fake_upload(file_path, key):
        uploaded_objects[key] = file_path.read_bytes()
        return True

    def fake_download_and_verify(key, destination):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(uploaded_objects[key])
        return True

    fake_data_agent.download_file.side_effect = fake_download
    fake_data_agent.calculate_sha256.side_effect = lambda p: "a" * 64
    fake_data_agent.upload_file.side_effect = fake_upload
    fake_data_agent.download_and_verify_file.side_effect = fake_download_and_verify

    monkeypatch.setattr(orch_module, "DataAgent", lambda settings=None: fake_data_agent)
    monkeypatch.setattr(Orchestrator, "_get_champion_metrics", lambda self: None)
    monkeypatch.setattr(
        orch_module.TrainingAgent,
        "log_to_mlflow",
        lambda self, *args, **kwargs: True,
    )

    orchestrator = Orchestrator(settings=cfg)
    assert orchestrator.run() is True

    manifest_file = cfg.manifest_dir / "manifest.json"
    assert manifest_file.is_file()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["sha256"] == "a" * 64
    assert manifest["run_id"] == orchestrator.run_id
    assert cfg.model_local_path.is_file()
    assert cfg.validation_report_path.is_file()


def test_orchestrator_stops_when_validation_rejects(tmp_path, monkeypatch):
    cfg = _tmp_settings(tmp_path)
    cfg.validation_thresholds = {
        "accuracy": 0.9999,
        "precision_malignant": 0.9999,
        "recall_malignant": 0.9999,
        "f1_malignant": 0.9999,
    }

    source_fixture = tmp_path / "remote_bucket" / "breast_cancer.csv"
    _write_raw_breast_cancer(source_fixture)

    fake_data_agent = MagicMock()
    fake_data_agent.test_connection.return_value = True
    fake_data_agent.download_file.side_effect = lambda n, d: (
        d.parent.mkdir(parents=True, exist_ok=True),
        shutil.copy2(source_fixture, d),
        True,
    )[-1]
    fake_data_agent.calculate_sha256.return_value = "b" * 64
    fake_data_agent.upload_file.return_value = True
    fake_data_agent.download_and_verify_file.return_value = True

    monkeypatch.setattr(orch_module, "DataAgent", lambda settings=None: fake_data_agent)
    monkeypatch.setattr(Orchestrator, "_get_champion_metrics", lambda self: None)

    orchestrator = Orchestrator(settings=cfg)
    assert orchestrator.run() is False
    # Modèle ne doit pas être sauvegardé si rejeté
    assert not cfg.model_local_path.exists()
