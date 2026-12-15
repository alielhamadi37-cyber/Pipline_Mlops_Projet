from types import SimpleNamespace
from unittest.mock import MagicMock

from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST

from scripts.bootstrap_mlflow_auth import ROLE_PERMISSIONS, _ensure_role, _ensure_user


def test_bootstrap_creates_missing_user_and_rotates_existing_password():
    client = MagicMock()
    client.get_user.side_effect = MlflowException(
        "User not found",
        RESOURCE_DOES_NOT_EXIST,
    )

    _ensure_user(client, "pipeline-release", "initial-password")

    client.create_user.assert_called_once_with("pipeline-release", "initial-password")
    client.update_user_admin.assert_called_with("pipeline-release", False)

    client.get_user.side_effect = None
    _ensure_user(client, "pipeline-release", "rotated-password")

    client.update_user_password.assert_called_once_with(
        "pipeline-release",
        "rotated-password",
    )


def test_bootstrap_role_grants_are_idempotent():
    client = MagicMock()
    role = SimpleNamespace(id=7, name="pipeline-release_agent")
    client.list_roles.return_value = [role]
    client.list_role_permissions.return_value = [
        SimpleNamespace(
            resource_type="workspace",
            resource_pattern="*",
            permission="USE",
            id=3,
        ),
        SimpleNamespace(
            resource_type="registered_model",
            resource_pattern="*",
            permission="MANAGE",
            id=4,
        )
    ]

    role_id = _ensure_role(
        client,
        "pipeline-release_agent",
        (
            ("workspace", "*", "USE"),
            ("registered_model", "*", "EDIT"),
        ),
    )

    assert role_id == 7
    client.create_role.assert_not_called()
    client.remove_role_permission.assert_called_once_with(4)
    client.add_role_permission.assert_called_once_with(
        role_id=7,
        resource_type="registered_model",
        resource_pattern="*",
        permission="EDIT",
    )


def test_serving_can_validate_model_run_without_release_permissions():
    permissions = set(ROLE_PERMISSIONS["serving"])

    assert ("experiment", "*", "READ") in permissions
    assert ("registered_model", "*", "READ") in permissions
    assert ("registered_model", "*", "EDIT") not in permissions
