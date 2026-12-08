import json
import os
import re
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.middleware.cors import CORSMiddleware

from agents.data_agent.data_agent import DataAgent
from config import Settings, get_settings, mlflow_auth_context
from security.mlflow_alias_auth import is_authorized_request
from serving.app import create_app
import serving.app as serving_app


def test_security_sensitive_defaults_are_fail_closed(monkeypatch):
    monkeypatch.delenv("HUMAN_APPROVAL_REQUIRED", raising=False)
    monkeypatch.delenv("ALLOW_LOCAL_MODEL_FALLBACK", raising=False)

    cfg = Settings()

    assert cfg.human_approval_required is True
    assert cfg.allow_local_model_fallback is False


def test_no_hardcoded_s3_default_credentials(monkeypatch):
    for key in [
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "DATA_AGENT_AWS_ACCESS_KEY_ID",
        "DATA_AGENT_AWS_SECRET_ACCESS_KEY",
        "SERVING_AWS_ACCESS_KEY_ID",
        "SERVING_AWS_SECRET_ACCESS_KEY",
    ]:
        monkeypatch.delenv(key, raising=False)

    cfg = Settings(
        data_agent_aws_access_key_id=None,
        data_agent_aws_secret_access_key=None,
        serving_aws_access_key_id=None,
        serving_aws_secret_access_key=None,
    )

    with pytest.raises(ValueError):
        cfg.resolve_s3_credentials("data_agent")

    with pytest.raises(ValueError):
        DataAgent(settings=cfg)


def test_s3_credentials_are_component_specific_and_fail_closed(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "shared-admin-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "shared-admin-secret")
    cfg = Settings(
        data_agent_aws_access_key_id="data-key",
        data_agent_aws_secret_access_key="data-secret",
        serving_aws_access_key_id="serving-key",
        serving_aws_secret_access_key="serving-secret",
    )

    assert cfg.resolve_s3_credentials("data_agent") == ("data-key", "data-secret")
    assert cfg.resolve_s3_credentials("serving") == ("serving-key", "serving-secret")

    without_serving = Settings(serving_aws_access_key_id=None, serving_aws_secret_access_key=None)
    with pytest.raises(ValueError, match="serving"):
        without_serving.resolve_s3_credentials("serving")
    with pytest.raises(ValueError, match="inconnu"):
        cfg.resolve_s3_credentials("default")


def test_component_mlflow_credentials_and_context_restoration(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "previous-user")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "previous-password")
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", "stale-token")
    cfg = Settings(
        training_agent_mlflow_username="train-agent",
        training_agent_mlflow_password="train-password",
        validation_agent_mlflow_username="validation-agent",
        validation_agent_mlflow_password="validation-password",
        serving_mlflow_username="serving-agent",
        serving_mlflow_password="serving-password",
        release_agent_mlflow_username="release-agent",
        release_agent_mlflow_password="release-password",
    )

    assert cfg.resolve_mlflow_credentials("training_agent") == (
        "train-agent",
        "train-password",
    )
    assert cfg.resolve_mlflow_credentials("validation_agent") == (
        "validation-agent",
        "validation-password",
    )
    assert cfg.resolve_mlflow_credentials("serving") == (
        "serving-agent",
        "serving-password",
    )
    assert cfg.resolve_mlflow_credentials("release_agent") == (
        "release-agent",
        "release-password",
    )

    with mlflow_auth_context(cfg, "training_agent"):
        assert os.environ["MLFLOW_TRACKING_USERNAME"] == "train-agent"
        assert os.environ["MLFLOW_TRACKING_PASSWORD"] == "train-password"
        assert "MLFLOW_TRACKING_TOKEN" not in os.environ

    assert os.environ["MLFLOW_TRACKING_USERNAME"] == "previous-user"
    assert os.environ["MLFLOW_TRACKING_PASSWORD"] == "previous-password"
    assert os.environ["MLFLOW_TRACKING_TOKEN"] == "stale-token"

    with pytest.raises(ValueError):
        cfg.resolve_mlflow_credentials("unknown_component")

    with pytest.raises(ValueError, match="Identifiants MLflow incomplets"):
        Settings(
            release_agent_mlflow_username="release-agent",
            release_agent_mlflow_password=None,
        ).resolve_mlflow_credentials("release_agent")


def test_only_release_agent_can_modify_registered_model_aliases():
    alias_path = "/api/2.0/mlflow/registered-models/alias"
    assert not is_authorized_request(
        "training-agent",
        "release-agent",
        "POST",
        alias_path,
    )
    assert not is_authorized_request(
        "serving-agent",
        "release-agent",
        "DELETE",
        alias_path,
    )
    assert is_authorized_request(
        "release-agent",
        "release-agent",
        "POST",
        alias_path,
    )
    assert is_authorized_request(
        "serving-agent",
        "release-agent",
        "GET",
        alias_path,
    )


def test_cors_origins_configurable_and_wildcard_rejected(monkeypatch):
    monkeypatch.delenv("CORS_ALLOWED_ORIGINS", raising=False)
    default_cfg = Settings()
    assert default_cfg.cors_allowed_origins == [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]

    monkeypatch.setenv(
        "CORS_ALLOWED_ORIGINS",
        "https://mlops.example.edu, http://localhost:3000",
    )
    custom_cfg = get_settings()
    assert custom_cfg.cors_allowed_origins == [
        "https://mlops.example.edu",
        "http://localhost:3000",
    ]

    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "*")
    with pytest.raises(ValueError):
        get_settings()


def test_fastapi_cors_middleware_uses_configured_origins():
    cfg = Settings(cors_allowed_origins=["http://localhost:3000"])
    app = create_app(settings=cfg, loader=MagicMock())

    cors_middlewares = [
        mw for mw in app.user_middleware if mw.cls is CORSMiddleware
    ]
    assert len(cors_middlewares) == 1
    kwargs = cors_middlewares[0].kwargs
    assert kwargs["allow_origins"] == ["http://localhost:3000"]
    assert "*" not in kwargs["allow_origins"]
    assert kwargs["allow_methods"] == ["GET", "POST", "OPTIONS"]
    assert kwargs["allow_headers"] == ["Authorization", "Content-Type"]


def test_dashboard_services_handles_missing_s3_credentials():
    cfg = Settings(
        serving_aws_access_key_id=None,
        serving_aws_secret_access_key=None,
        mlflow_tracking_uri="http://127.0.0.1:59999",
    )
    app = create_app(settings=cfg, loader=MagicMock())
    endpoint = next(
        route.endpoint
        for route in app.routes
        if getattr(route, "path", None) == "/dashboard/services"
    )
    res = endpoint()
    assert res["services"]["object_storage"]["status"] == "unavailable"


def test_dashboard_services_checks_mlflow_artifact_bucket(monkeypatch):
    s3_client = MagicMock()
    monkeypatch.setattr(serving_app, "urlopen", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr("boto3.client", MagicMock(return_value=s3_client))
    cfg = Settings(
        serving_aws_access_key_id="serving-key",
        serving_aws_secret_access_key="serving-secret",
        s3_bucket="datasets",
        mlflow_artifacts_bucket="mlflow-artifacts",
    )
    app = create_app(settings=cfg, loader=MagicMock())
    endpoint = next(
        route.endpoint
        for route in app.routes
        if getattr(route, "path", None) == "/dashboard/services"
    )

    res = endpoint()

    assert res["services"]["object_storage"]["status"] == "healthy"
    s3_client.head_bucket.assert_called_once_with(Bucket="mlflow-artifacts")


def test_docker_compose_has_no_hardcoded_admin_secret():
    compose_text = Path("docker-compose.yml").read_text(encoding="utf-8")
    assert "AWS_ACCESS_KEY_ID: ${AWS_ACCESS_KEY_ID" not in compose_text
    assert "AWS_SECRET_ACCESS_KEY: ${AWS_SECRET_ACCESS_KEY" not in compose_text
    assert "${MLFLOW_S3_ACCESS_KEY_ID:?" in compose_text
    assert "${SERVING_AWS_ACCESS_KEY_ID:?" in compose_text
    assert "${DATA_AGENT_AWS_ACCESS_KEY_ID:?" in compose_text


def test_seaweedfs_identity_template_scopes_each_component():
    script = Path("security/seaweedfs-entrypoint.sh").read_text(encoding="utf-8")
    match = re.search(r"cat > \"\$config_path\" <<EOF\n(.*?)\nEOF", script, re.DOTALL)
    assert match is not None
    values = {
        "SEAWEEDFS_ADMIN_ACCESS_KEY_ID": "admin-key",
        "SEAWEEDFS_ADMIN_SECRET_ACCESS_KEY": "admin-secret",
        "DATA_AGENT_AWS_ACCESS_KEY_ID": "data-key",
        "DATA_AGENT_AWS_SECRET_ACCESS_KEY": "data-secret",
        "SERVING_AWS_ACCESS_KEY_ID": "serving-key",
        "SERVING_AWS_SECRET_ACCESS_KEY": "serving-secret",
        "MLFLOW_S3_ACCESS_KEY_ID": "mlflow-key",
        "MLFLOW_S3_SECRET_ACCESS_KEY": "mlflow-secret",
        "S3_BUCKET": "mlops-datasets",
        "MLFLOW_ARTIFACTS_BUCKET": "mlflow-artifacts",
    }
    rendered = re.sub(
        r"\$([A-Z][A-Z0-9_]*)",
        lambda item: values[item.group(1)],
        match.group(1),
    )
    identities = {
        identity["name"]: identity
        for identity in json.loads(rendered)["identities"]
    }

    assert identities["seaweedfs-admin"]["actions"] == ["Admin"]
    assert identities["pipeline-data-agent"]["actions"] == [
        "Read:mlops-datasets",
        "Write:mlops-datasets",
        "List:mlops-datasets",
    ]
    assert identities["pipeline-serving"]["actions"] == [
        "Read:mlflow-artifacts",
        "List:mlflow-artifacts",
    ]
    assert identities["mlflow-artifacts"]["actions"] == [
        "Read:mlflow-artifacts",
        "Write:mlflow-artifacts",
        "List:mlflow-artifacts",
    ]
