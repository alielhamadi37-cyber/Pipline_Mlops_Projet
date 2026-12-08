import os


def is_registered_model_alias_mutation(method: str, path: str) -> bool:
    return (
        method.upper() in {"POST", "DELETE"}
        and path.rstrip("/").endswith("/registered-models/alias")
    )


def is_authorized_request(
    username: str,
    release_username: str,
    method: str,
    path: str,
) -> bool:
    if not is_registered_model_alias_mutation(method, path):
        return True
    return bool(release_username) and username == release_username


def authenticate_request():
    from flask import Response, request
    from mlflow.server.auth import authenticate_request_basic_auth

    authorization = authenticate_request_basic_auth()
    if isinstance(authorization, Response):
        return authorization

    release_username = os.getenv("MLFLOW_RELEASE_AGENT_USERNAME", "").strip()
    if not is_authorized_request(
        authorization.username,
        release_username,
        request.method,
        request.path,
    ):
        return Response(
            "Only the Release Agent may modify registered-model aliases.",
            status=403,
        )
    return authorization
