import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from agents.validation_agent.validation_agent import ValidationAgent
from config import Settings
from orchestration.pipeline_state import PipelineState
from orchestration.audit_log import AuditLog
from orchestration.human_approval import HumanApprovalStore
from agents.release_agent import ReleaseAgent

APPROVAL_SIGNING_KEY = "test-only-approval-signing-key-32-bytes"


def test_pipeline_state_save_resume_and_transition(tmp_path):
    state = PipelineState(run_id="run-test")
    state.transition("RUNNING")
    state.dataset_sha256 = "a" * 64
    state.mark_completed("DataAgent")
    state.save(tmp_path)

    restored = PipelineState.load("run-test", tmp_path)
    assert restored.run_id == "run-test"
    assert restored.status == "RUNNING"
    assert restored.dataset_sha256 == "a" * 64
    assert "DataAgent" in restored.completed_agents


def test_pipeline_state_rejects_invalid_transition():
    state = PipelineState(run_id="run-test")
    with pytest.raises(ValueError):
        state.transition("COMPLETED")


def test_append_only_audit_log(tmp_path):
    audit = AuditLog("run-audit", tmp_path)
    audit.record("DataAgent", "dataset", "upload", "SUCCESS", metadata={"sha256": "abc"})
    audit.record("TrainingAgent", "training", "train", "SUCCESS")

    events = [
        json.loads(line)
        for line in audit.path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(events) == 2
    assert events[0]["event_id"]
    assert events[1]["run_id"] == "run-audit"


def test_human_approval_blocks_release_and_allows_approval(tmp_path):
    approvals = HumanApprovalStore(tmp_path, APPROVAL_SIGNING_KEY)
    state = PipelineState(
        run_id="run-release",
        status="PENDING_APPROVAL",
        model_version="3",
        quality_gate_status="ACCEPTED",
        approval_status="WAITING_APPROVAL",
    )
    state.save(tmp_path)
    qa_path = tmp_path / "runs" / "run-release" / "qa_report.json"
    qa_path.write_text(
        json.dumps({"run_id": "run-release", "quality_gate": {"status": "PASS"}}),
        encoding="utf-8",
    )
    release = ReleaseAgent(
        tmp_path,
        settings=Settings(
            approval_signing_key=APPROVAL_SIGNING_KEY,
            github_release_token="test-token",
            github_release_repository="owner/repo",
        ),
    )
    release.dispatch_approved_deployment = MagicMock(
        return_value={"dispatched": True, "status": "QUEUED"}
    )

    blocked = release.deploy("run-release", "ACCEPTED", "3")
    assert blocked["deployed"] is False

    approvals.decide("run-release", "reviewer@example.com", "APPROVED", "validated")
    deployed = release.deploy("run-release", "ACCEPTED", "3")
    assert deployed["deployed"] is False
    assert deployed["dispatched"] is True
    assert deployed["status"] == "QUEUED"
    release.dispatch_approved_deployment.assert_called_once_with("run-release", "3")

    rejected = release.deploy("run-rejected", "ACCEPTED", "4")
    assert rejected["deployed"] is False


def test_human_approval_signature_detects_tampering(tmp_path):
    approvals = HumanApprovalStore(tmp_path, APPROVAL_SIGNING_KEY)
    approvals.decide("run-signed", "reviewer", "APPROVED", "QA validée")

    record = json.loads(approvals.path.read_text(encoding="utf-8"))
    record["reason"] = "modified"
    approvals.path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Signature d'approbation invalide"):
        approvals.get("run-signed")


def test_release_agent_promotes_only_approved_model_for_matching_run(
    tmp_path,
    monkeypatch,
):
    import mlflow

    run_id = "run-promote"
    state = PipelineState(
        run_id=run_id,
        status="PENDING_APPROVAL",
        model_version="3",
        quality_gate_status="ACCEPTED",
        approval_status="WAITING_APPROVAL",
    )
    state.save(tmp_path)
    qa_path = tmp_path / "runs" / run_id / "qa_report.json"
    qa_path.write_text(
        json.dumps({"run_id": run_id, "quality_gate": {"status": "PASS"}}),
        encoding="utf-8",
    )
    HumanApprovalStore(tmp_path, APPROVAL_SIGNING_KEY).decide(
        run_id, "reviewer", "APPROVED", "QA validée"
    )

    fake_client = MagicMock()
    fake_client.get_model_version.return_value = SimpleNamespace(
        run_id="mlflow-run-3"
    )
    fake_client.get_run.return_value = SimpleNamespace(
        data=SimpleNamespace(tags={"pipeline_run_id": run_id})
    )
    monkeypatch.setattr(mlflow, "MlflowClient", lambda **kwargs: fake_client)

    release = ReleaseAgent(
        tmp_path,
        settings=Settings(
            mlflow_tracking_uri="http://mlflow.test",
            mlflow_model_name="BreastCancerRandomForest",
            mlflow_model_alias="champion",
            approval_signing_key=APPROVAL_SIGNING_KEY,
        ),
    )

    result = release.promote_approved_model(run_id, "3")

    assert result == {
        "promoted": True,
        "model_name": "BreastCancerRandomForest",
        "model_version": "3",
        "alias": "champion",
    }
    fake_client.set_registered_model_alias.assert_called_once_with(
        name="BreastCancerRandomForest",
        alias="champion",
        version="3",
    )


def test_release_agent_dispatches_only_the_approved_candidate(
    tmp_path,
    monkeypatch,
):
    import agents.release_agent.release_agent as release_module
    import mlflow

    run_id = "run_20261208_120000_deadbeef"
    state = PipelineState(
        run_id=run_id,
        status="PENDING_APPROVAL",
        model_version="9",
        quality_gate_status="ACCEPTED",
        approval_status="WAITING_APPROVAL",
    )
    state.save(tmp_path)
    qa_path = tmp_path / "runs" / run_id / "qa_report.json"
    qa_path.write_text(
        json.dumps({"run_id": run_id, "quality_gate": {"status": "PASS"}}),
        encoding="utf-8",
    )
    HumanApprovalStore(tmp_path, APPROVAL_SIGNING_KEY).decide(
        run_id, "reviewer", "APPROVED", "QA validée"
    )

    fake_client = MagicMock()
    fake_client.get_model_version.return_value = SimpleNamespace(
        run_id="mlflow-run-9"
    )
    fake_client.get_run.return_value = SimpleNamespace(
        data=SimpleNamespace(tags={"pipeline_run_id": run_id})
    )
    monkeypatch.setattr(mlflow, "MlflowClient", lambda **kwargs: fake_client)
    response = MagicMock()
    response.status = 204
    response.__enter__.return_value = response
    requests = []

    def fake_urlopen(request, timeout):
        requests.append((request, timeout))
        return response

    monkeypatch.setattr(release_module, "urlopen", fake_urlopen)

    release = ReleaseAgent(
        tmp_path,
        settings=Settings(
            mlflow_tracking_uri="http://mlflow.test",
            mlflow_model_name="BreastCancerRandomForest",
            approval_signing_key=APPROVAL_SIGNING_KEY,
            github_release_token="test-github-token",
            github_release_repository="owner/repo",
            github_release_ref="main",
            github_release_workflow="release.yml",
        ),
    )

    result = release.dispatch_approved_deployment(run_id, "9")

    assert result == {
        "dispatched": True,
        "workflow": "release.yml",
        "ref": "main",
        "run_id": run_id,
        "model_version": "9",
        "status": "QUEUED",
    }
    request, timeout = requests[0]
    assert request.full_url == (
        "https://api.github.com/repos/owner/repo/actions/workflows/"
        "release.yml/dispatches"
    )
    assert json.loads(request.data) == {
        "ref": "main",
        "inputs": {"run_id": run_id, "model_version": "9"},
    }
    assert timeout == 15
    fake_client.set_registered_model_alias.assert_not_called()


def test_release_agent_requires_real_github_configuration(tmp_path):
    release = ReleaseAgent(
        tmp_path,
        settings=Settings(approval_signing_key=APPROVAL_SIGNING_KEY),
    )

    with pytest.raises(RuntimeError, match="GITHUB_RELEASE_TOKEN"):
        release.require_deployment_configuration()


def test_release_agent_refuses_model_from_another_pipeline_run(
    tmp_path,
    monkeypatch,
):
    import mlflow

    run_id = "run-promote"
    state = PipelineState(
        run_id=run_id,
        status="PENDING_APPROVAL",
        model_version="3",
        quality_gate_status="ACCEPTED",
        approval_status="WAITING_APPROVAL",
    )
    state.save(tmp_path)
    qa_path = tmp_path / "runs" / run_id / "qa_report.json"
    qa_path.write_text(
        json.dumps({"run_id": run_id, "quality_gate": {"status": "PASS"}}),
        encoding="utf-8",
    )
    HumanApprovalStore(tmp_path, APPROVAL_SIGNING_KEY).decide(
        run_id, "reviewer", "APPROVED", "QA validée"
    )

    fake_client = MagicMock()
    fake_client.get_model_version.return_value = SimpleNamespace(
        run_id="mlflow-run-3"
    )
    fake_client.get_run.return_value = SimpleNamespace(
        data=SimpleNamespace(tags={"pipeline_run_id": "different-run"})
    )
    monkeypatch.setattr(mlflow, "MlflowClient", lambda **kwargs: fake_client)
    release = ReleaseAgent(
        tmp_path,
        settings=Settings(
            mlflow_tracking_uri="http://mlflow.test",
            mlflow_model_name="BreastCancerRandomForest",
            mlflow_model_alias="champion",
            approval_signing_key=APPROVAL_SIGNING_KEY,
        ),
    )

    with pytest.raises(ValueError, match="n'appartient pas à l'exécution"):
        release.promote_approved_model(run_id, "3")

    fake_client.set_registered_model_alias.assert_not_called()


def test_validation_champion_comparison_and_qa_robustness(tmp_path):
    validator = ValidationAgent(report_path=tmp_path / "validation.json")
    metrics = {
        "accuracy": 0.95,
        "precision_malignant": 0.94,
        "recall_malignant": 0.93,
        "f1_malignant": 0.92,
    }
    assert validator.validate(metrics) is True

    comparison = validator.compare_champion(
        metrics,
        {"accuracy": 0.94, "precision_malignant": 0.93, "recall_malignant": 0.92, "f1_malignant": 0.91},
    )
    assert comparison["decision"] == "ACCEPT_CANDIDATE"
    assert "accuracy" in comparison["differences"]

    no_champion = validator.compare_champion(metrics, None)
    assert no_champion["decision"] == "NO_CHAMPION"

    frame = pd.DataFrame({"feature": [1.0, 2.0, None, 1000000.0]})
    robustness = validator.robustness_check(frame)
    assert robustness["status"] == "PASS"
    assert robustness["checks"]["missing_values"] == 1
    assert robustness["checks"]["controlled_perturbation"] == "applied_without_mutating_source"
