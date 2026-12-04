from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi import HTTPException
import joblib
from pydantic import ValidationError
import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier

from config import Settings
from serving.app import create_app, load_model_into_app
from serving.model_loader import LoadedModel, ModelRegistryLoader
from serving.schemas import (
    FEATURE_NAMES,
    SAMPLE_FEATURES,
    BatchPredictionRequest,
    PredictionRequest,
)


def _get_endpoint(app, path: str, method: str):
    for route in app.routes:
        if getattr(route, "path", None) == path and method in getattr(route, "methods", set()):
            return route.endpoint
    raise AssertionError(f"Route {method} {path} introuvable")


@pytest.fixture
def trained_local_model(tmp_path):
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data[FEATURE_NAMES]
    y = dataset.target
    clf = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=42)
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
        version="4", run_id="run-xyz"
    )
    fake_mlflow.MlflowClient.return_value = fake_client
    fake_mlflow.sklearn.load_model.return_value = fake_model

    monkeypatch.setattr(loader, "_get_mlflow", lambda: fake_mlflow)

    loaded = loader.load()
    assert loaded.source == "mlflow_registry"
    assert loaded.version == "4"
    assert loaded.run_id == "run-xyz"
    assert loaded.uri == "models:/BreastCancerRandomForest@champion"


def test_model_loader_falls_back_to_latest_version_when_alias_missing(tmp_path, monkeypatch):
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
    fake_client.get_model_version_by_alias.side_effect = RuntimeError("no alias")
    fake_client.search_model_versions.return_value = [
        SimpleNamespace(version="1", run_id="r1"),
        SimpleNamespace(version="5", run_id="r5"),
    ]
    fake_mlflow.MlflowClient.return_value = fake_client
    fake_mlflow.sklearn.load_model.return_value = fake_model

    monkeypatch.setattr(loader, "_get_mlflow", lambda: fake_mlflow)

    loaded = loader.load()
    assert loaded.source == "mlflow_registry"
    assert loaded.version == "5"
    assert loaded.uri == "models:/BreastCancerRandomForest/5"


def test_model_loader_falls_back_to_local_joblib(trained_local_model, monkeypatch):
    model_path, _ = trained_local_model
    cfg = Settings(
        mlflow_tracking_uri="http://127.0.0.1:5999",
        model_local_path=model_path,
        allow_local_model_fallback=True,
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
