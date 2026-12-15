from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mlflow.server.auth.client import AuthServiceClient


WORKSPACE = "default"
ACCOUNT_ENVIRONMENTS = {
    "training_agent": (
        "TRAINING_AGENT_MLFLOW_USERNAME",
        "TRAINING_AGENT_MLFLOW_PASSWORD",
    ),
    "validation_agent": (
        "VALIDATION_AGENT_MLFLOW_USERNAME",
        "VALIDATION_AGENT_MLFLOW_PASSWORD",
    ),
    "serving": ("SERVING_MLFLOW_USERNAME", "SERVING_MLFLOW_PASSWORD"),
    "release_agent": (
        "RELEASE_AGENT_MLFLOW_USERNAME",
        "RELEASE_AGENT_MLFLOW_PASSWORD",
    ),
}
ROLE_PERMISSIONS = {
    "training_agent": (
        ("workspace", "*", "USE"),
        ("experiment", "*", "EDIT"),
        ("registered_model", "*", "EDIT"),
    ),
    "validation_agent": (
        ("workspace", "*", "USE"),
        ("experiment", "*", "READ"),
        ("registered_model", "*", "READ"),
        ("registered_model_version", "*", "READ"),
    ),
    "serving": (
        ("workspace", "*", "USE"),
        ("experiment", "*", "READ"),
        ("registered_model", "*", "READ"),
        ("registered_model_version", "*", "READ"),
    ),
    "release_agent": (
        ("workspace", "*", "USE"),
        ("experiment", "*", "READ"),
        ("registered_model", "*", "EDIT"),
        ("registered_model_version", "*", "READ"),
    ),
}


def _required_environment(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"La variable d'environnement {name} doit être configurée.")
    return value


def _required_password(name: str) -> str:
    value = _required_environment(name)
    if len(value) < 24:
        raise ValueError(f"{name} doit contenir au moins 24 caractères.")
    return value


def _ensure_user(client: AuthServiceClient, username: str, password: str) -> None:
    from mlflow.exceptions import MlflowException

    try:
        client.get_user(username)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        client.create_user(username, password)
    else:
        client.update_user_password(username, password)
    client.update_user_admin(username, False)


def _ensure_role(
    client: AuthServiceClient,
    role_name: str,
    permissions: tuple[tuple[str, str, str], ...],
) -> int:
    roles = {
        role.name: role
        for role in client.list_roles(workspace=WORKSPACE)
    }
    role = roles.get(role_name)
    if role is None:
        role = client.create_role(workspace=WORKSPACE, name=role_name)

    existing_permissions = client.list_role_permissions(role.id)
    desired_permissions = set(permissions)
    existing = {
        (item.resource_type, item.resource_pattern, item.permission)
        for item in existing_permissions
    }
    for resource_type, resource_pattern, permission in permissions:
        grant = (resource_type, resource_pattern, permission)
        if grant not in existing:
            client.add_role_permission(
                role_id=role.id,
                resource_type=resource_type,
                resource_pattern=resource_pattern,
                permission=permission,
            )
    for item in existing_permissions:
        grant = (item.resource_type, item.resource_pattern, item.permission)
        if grant not in desired_permissions:
            client.remove_role_permission(item.id)
    return role.id


def bootstrap() -> None:
    from mlflow.server.auth.client import AuthServiceClient

    admin_username = _required_environment("MLFLOW_AUTH_ADMIN_USERNAME")
    admin_password = _required_password("MLFLOW_AUTH_ADMIN_PASSWORD")
    os.environ["MLFLOW_TRACKING_USERNAME"] = admin_username
    os.environ["MLFLOW_TRACKING_PASSWORD"] = admin_password

    client = AuthServiceClient(
        os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    )
    configured_usernames = []
    configured_passwords = [admin_password]
    for component, (username_env, password_env) in ACCOUNT_ENVIRONMENTS.items():
        username = _required_environment(username_env)
        password = _required_password(password_env)
        if username == admin_username or username in configured_usernames:
            raise ValueError("Les comptes MLflow doivent avoir des noms distincts.")
        if password in configured_passwords:
            raise ValueError("Chaque compte MLflow doit avoir un mot de passe distinct.")
        configured_usernames.append(username)
        configured_passwords.append(password)
        _ensure_user(client, username, password)

        role_id = _ensure_role(
            client,
            f"pipeline-{component}",
            ROLE_PERMISSIONS[component],
        )
        assigned_roles = client.list_user_roles(username)
        for assigned_role in assigned_roles:
            if assigned_role.id != role_id:
                client.unassign_role(username, assigned_role.id)
        if all(role.id != role_id for role in assigned_roles):
            client.assign_role(username, role_id)

    print("Comptes de service MLflow et permissions configurés.")


if __name__ == "__main__":
    bootstrap()
