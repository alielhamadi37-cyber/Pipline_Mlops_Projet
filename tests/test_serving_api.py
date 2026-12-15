
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi import HTTPException
import joblib
from pydantic import ValidationError
import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier

from agents.release_agent import ReleaseAgent
from config import Settings
from serving.app import create_app, load_model_into_app
from serving.model_loader import LoadedModel, ModelRegistryLoader
from serving.schemas import (
    FEATURE_NAMES,
    SAMPLE_FEATURES,
    BatchPredictionRequest,
    PredictionRequest,
)

APPROVAL_SIGNING_KEY = "test-only-approval-signing-key-32-bytes"


def _get_endpoint(app, path: str, method: str):
    for route in app.routes:
        if (
            getattr(route, "path", None) == path
            and method in getattr(route, "methods", set())
        ):
            return route.endpoint
    raise AssertionError(f"Route {method} {path} introuvable")


@pytest.fixture
def trained_local_model(tmp_path):
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data[FEATURE_NAMES]
    y = dataset.target

    clf = RandomForestClassifier(
        n_estimators=10,
        max_depth=3,
        random_state=42,
    )
    clf.fit(X, y)

    model_path = tmp_path / "random_forest.joblib"
    joblib.dump(clf, model_path)

    return model_path, clf


def test_model_loader_prefers_mlflow_registry_alias(tmp_path, monkeypatch):
    cfg = Settings(
        mlflow_tracking_uri="http://127.0.0.1:5000",
        mlflow_model_name="BreastCancerRandomForest",
        mlflow_model_alias="champion",
        model_local_path=tmp_path / "missing.joblib",
        allow_local_model_fallback=False,
    )
    loader = ModelRegistryLoader(settings=cfg)

    fake_model = MagicMock()
    fake_mlflow = MagicMock()
    fake_client = MagicMock()

    fake_client.get_model_version_by_alias.return_value = SimpleNamespace(
        version="4",
        run_id="run-xyz",
    )
    fake_mlflow.MlflowClient.return_value = fake_client
    fake_mlflow.sklearn.load_model.return_value = fake_model

    monkeypatch.setattr(loader, "_get_mlflow", lambda: fake_mlflow)

    loaded = loader.load()

    assert loaded.source == "mlflow_registry"
    assert loaded.version == "4"
    assert loaded.run_id == "run-xyz"
    assert loaded.uri == "models:/BreastCancerRandomForest@champion"


def test_model_loader_uses_approved_pinned_version_when_configured(
    tmp_path,
    monkeypatch,
):
    cfg = Settings(
        mlflow_tracking_uri="http://127.0.0.1:5000",
        mlflow_model_name="BreastCancerRandomForest",
        mlflow_model_alias="champion",
        mlflow_model_version="7",
        model_local_path=tmp_path / "missing.joblib",
        allow_local_model_fallback=False,
    )
    loader = ModelRegistryLoader(settings=cfg)
    fake_model = MagicMock()
    fake_mlflow = MagicMock()
    fake_client = MagicMock()
    fake_client.get_model_version.return_value = SimpleNamespace(
        version="7",
        run_id="run-approved",
    )
    fake_mlflow.MlflowClient.return_value = fake_client
    fake_mlflow.sklearn.load_model.return_value = fake_model
    monkeypatch.setattr(loader, "_get_mlflow", lambda: fake_mlflow)

    loaded = loader.load()

    assert loaded.version == "7"
    assert loaded.run_id == "run-approved"
    assert loaded.uri == "models:/BreastCancerRandomForest/7"
    fake_client.get_model_version.assert_called_once_with(
        "BreastCancerRandomForest",
        "7",
    )
    fake_client.get_model_version_by_alias.assert_not_called()


def test_model_loader_refuses_latest_version_when_alias_missing(
    tmp_path,
    monkeypatch,
):
    cfg = Settings(
        mlflow_tracking_uri="http://127.0.0.1:5000",
        mlflow_model_name="BreastCancerRandomForest",
        mlflow_model_alias="champion",
        model_local_path=tmp_path / "missing.joblib",
        allow_local_model_fallback=False,
    )
    loader = ModelRegistryLoader(settings=cfg)

    fake_mlflow = MagicMock()
    fake_client = MagicMock()

    fake_client.get_model_version_by_alias.side_effect = RuntimeError("no alias")
    fake_mlflow.MlflowClient.return_value = fake_client

    monkeypatch.setattr(loader, "_get_mlflow", lambda: fake_mlflow)

    with pytest.raises(RuntimeError, match="Impossible de charger le modèle depuis MLflow"):
        loader.load()

    fake_client.search_model_versions.assert_not_called()
    fake_mlflow.sklearn.load_model.assert_not_called()


def test_model_loader_falls_back_to_local_joblib(
    trained_local_model,
    monkeypatch,
):
    model_path, _ = trained_local_model

    cfg = Settings(
        mlflow_tracking_uri="http://127.0.0.1:5999",
        model_local_path=model_path,
        allow_local_model_fallback=True,
        human_approval_required=False,
    )
    loader = ModelRegistryLoader(settings=cfg)

    monkeypatch.setattr(
        loader,
        "_load_from_mlflow",
        lambda: (_ for _ in ()).throw(RuntimeError("MLflow down")),
    )

    loaded = loader.load()

    assert loaded.source == "local_joblib"
    assert loaded.version == "local"


def test_model_loader_disables_local_fallback_when_approval_is_required(
    trained_local_model,
    monkeypatch,
):
    model_path, _ = trained_local_model

    cfg = Settings(
        mlflow_tracking_uri="http://127.0.0.1:5999",
        model_local_path=model_path,
        allow_local_model_fallback=True,
        human_approval_required=True,
    )
    loader = ModelRegistryLoader(settings=cfg)

    monkeypatch.setattr(
        loader,
        "_load_from_mlflow",
        lambda: (_ for _ in ()).throw(RuntimeError("MLflow down")),
    )

    with pytest.raises(RuntimeError, match="Impossible de charger le modèle depuis MLflow"):
        loader.load()


def test_serving_endpoints_predict_and_health(trained_local_model):
    _, clf = trained_local_model

    loaded = LoadedModel(
        model=clf,
        source="mlflow_registry",
        model_name="BreastCancerRandomForest",
        model_alias="champion",
        version="2",
        run_id="run-abc",
    )

    fake_loader = MagicMock()
    fake_loader.load.return_value = loaded

    app = create_app(settings=Settings(), loader=fake_loader)
    load_model_into_app(app, fake_loader)

    health_res = _get_endpoint(app, "/health", "GET")()

    assert health_res.status == "ok"
    assert health_res.model_loaded is True
    assert health_res.model_source == "mlflow_registry"

    info_res = _get_endpoint(app, "/model/info", "GET")()

    assert info_res.model_version == "2"
    assert len(info_res.expected_features) == 30

    pred_res = _get_endpoint(app, "/predict", "POST")(
        PredictionRequest(features=SAMPLE_FEATURES)
    )

    assert pred_res.prediction in (0, 1)
    assert pred_res.diagnosis in ("Malignant", "Benign")
    assert set(pred_res.probabilities.keys()) == {"Malignant", "Benign"}
    assert pred_res.model_source == "mlflow_registry"

    batch_res = _get_endpoint(app, "/predict/batch", "POST")(
        BatchPredictionRequest(
            items=[
                PredictionRequest(features=SAMPLE_FEATURES),
                PredictionRequest(features=SAMPLE_FEATURES),
            ]
        )
    )

    assert batch_res.count == 2
    assert len(batch_res.predictions) == 2

    reload_res = _get_endpoint(app, "/model/reload", "POST")()

    assert reload_res.model_loaded is True


def test_serving_schema_rejects_incomplete_or_non_finite_features():
    with pytest.raises(ValidationError):
        PredictionRequest(features={"mean radius": 12.0})

    bad_features = dict(SAMPLE_FEATURES)
    bad_features["mean radius"] = float("nan")

    with pytest.raises(ValidationError):
        PredictionRequest(features=bad_features)


def test_serving_returns_503_when_model_unavailable():
    failing_loader = MagicMock()
    failing_loader.load.side_effect = RuntimeError("no model")

    app = create_app(settings=Settings(), loader=failing_loader)
    load_model_into_app(app, failing_loader)

    health_res = _get_endpoint(app, "/health", "GET")()

    assert health_res.status == "degraded"
    assert health_res.model_loaded is False

    with pytest.raises(HTTPException) as exc_info:
        _get_endpoint(app, "/predict", "POST")(
            PredictionRequest(features=SAMPLE_FEATURES)
        )

    assert exc_info.value.status_code == 503


def test_dashboard_lists_and_approves_existing_run(tmp_path, monkeypatch):
    run_id = "run-dashboard-test"
    runs_dir = tmp_path / "runs" / run_id
    runs_dir.mkdir(parents=True)

    (runs_dir / "state.json").write_text(
        '{"run_id":"run-dashboard-test","status":"PENDING_APPROVAL",'
        '"dataset_sha256":"abc","metrics":{},'
        '"quality_gate_status":"ACCEPTED",'
        '"approval_status":"WAITING_APPROVAL","model_version":"1",'
        '"updated_at":"2026-12-05T00:00:00+00:00"}',
        encoding="utf-8",
    )

    (runs_dir / "qa_report.json").write_text(
        '{"run_id":"run-dashboard-test","status":"PASS",'
        '"quality_gate":{"status":"PASS"}}',
        encoding="utf-8",
    )

    cfg = Settings(
        reports_dir=tmp_path,
        approval_api_token="test-token",
        approval_signing_key=APPROVAL_SIGNING_KEY,
        github_release_token="test-github-token",
        github_release_repository="owner/repo",
        github_release_ref="main",
        github_release_workflow="release.yml",
    )
    fake_loader = MagicMock()
    app = create_app(settings=cfg, loader=fake_loader)

    runs = _get_endpoint(app, "/dashboard/runs", "GET")()

    assert runs["count"] == 1
    assert runs["runs"][0]["run_id"] == run_id

    state = _get_endpoint(app, "/runs/{run_id}/state", "GET")(run_id)
    assert state["status"] == "PENDING_APPROVAL"

    qa = _get_endpoint(app, "/runs/{run_id}/qa", "GET")(run_id)
    assert qa["status"] == "PASS"

    from serving.app import ApprovalRequest

    approval_endpoint = _get_endpoint(
        app,
        "/dashboard/runs/{run_id}/approval",
        "POST",
    )
    dispatch_release = MagicMock(
        return_value={
            "dispatched": True,
            "status": "QUEUED",
            "model_version": "1",
        }
    )
    monkeypatch.setattr(
        ReleaseAgent,
        "dispatch_approved_deployment",
        dispatch_release,
    )

    # Vérifier qu'une approbation sans authentification est refusée.
    with pytest.raises(HTTPException) as auth_error:
        approval_endpoint(
            run_id,
            ApprovalRequest(
                approver="reviewer@test.local",
                decision="APPROVED",
            ),
            authorization=None,
        )

    assert auth_error.value.status_code == 403

    # Vérifier qu'une approbation authentifiée est acceptée.
    approval_res = approval_endpoint(
        run_id,
        ApprovalRequest(
            approver="reviewer@test.local",
            decision="APPROVED",
            reason="QA validée",
        ),
        authorization="Bearer test-token",
    )

    assert approval_res["approval"]["status"] == "APPROVED"
    assert approval_res["state"]["approval_status"] == "APPROVED"
    assert approval_res["deployment"]["dispatched"] is True
    assert approval_res["deployment"]["status"] == "QUEUED"
    assert not hasattr(app.state, "loaded_model")
    dispatch_release.assert_called_once_with(run_id=run_id, model_version="1")

    history = _get_endpoint(app, "/approvals", "GET")()
    assert history["history"][0]["status"] == "APPROVED"


def test_approval_rejected_when_run_is_not_waiting(tmp_path):
    run_id = "run-completed"
    run_dir = tmp_path / "runs" / run_id
    run_dir.mkdir(parents=True)

    (run_dir / "state.json").write_text(
        '{"run_id":"run-completed","status":"COMPLETED",'
        '"quality_gate_status":"ACCEPTED",'
        '"approval_status":"NOT_REQUESTED"}',
        encoding="utf-8",
    )

    cfg = Settings(
        reports_dir=tmp_path,
        approval_api_token="test-token",
        approval_signing_key=APPROVAL_SIGNING_KEY,
    )
    app = create_app(settings=cfg, loader=MagicMock())

    from serving.app import ApprovalRequest

    with pytest.raises(HTTPException) as error:
        _get_endpoint(
            app,
            "/dashboard/runs/{run_id}/approval",
            "POST",
        )(
            run_id,
            ApprovalRequest(
                approver="reviewer",
                decision="APPROVED",
            ),
            authorization="Bearer test-token",
        )

    assert error.value.status_code == 409


def test_pipeline_report_sync_imports_approved_candidate(tmp_path):
    import asyncio
    import io
    import json
    import zipfile

    run_id = "run-sync-test"
    token = "pipeline-report-sync-test-token-32-bytes"
    state = {
        "run_id": run_id,
        "status": "PENDING_APPROVAL",
        "approval_status": "WAITING_APPROVAL",
        "quality_gate_status": "ACCEPTED",
        "model_version": "12",
        "dataset_sha256": "a" * 64,
    }
    qa_report = {
        "run_id": run_id,
        "status": "PASS",
        "quality_gate": {"status": "PASS"},
    }
    archive_bytes = io.BytesIO()
    with zipfile.ZipFile(archive_bytes, "w") as archive:
        archive.writestr("state.json", json.dumps(state))
        archive.writestr("qa_report.json", json.dumps(qa_report))
        archive.writestr("manifest.json", json.dumps({"run_id": run_id}))

    class FakeRequest:
        async def stream(self):
            yield archive_bytes.getvalue()

    app = create_app(
        settings=Settings(
            reports_dir=tmp_path,
            pipeline_report_sync_token=token,
        ),
        loader=MagicMock(),
    )
    endpoint = _get_endpoint(
        app,
        "/internal/pipeline-runs/{run_id}/sync",
        "POST",
    )

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(endpoint(run_id, FakeRequest(), "Bearer wrong-token"))
    assert exc_info.value.status_code == 403

    result = asyncio.run(endpoint(run_id, FakeRequest(), f"Bearer {token}"))
    assert result == {
        "synced": True,
        "already_present": False,
        "run_id": run_id,
    }
    assert (tmp_path / "runs" / run_id / "state.json").is_file()
    assert (tmp_path / "runs" / run_id / "qa_report.json").is_file()

    retry = asyncio.run(endpoint(run_id, FakeRequest(), f"Bearer {token}"))
    assert retry["already_present"] is True
