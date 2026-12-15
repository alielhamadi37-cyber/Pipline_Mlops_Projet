"""Promote an approved MLflow model version to the serving alias.

Called by the "Release Serving to Kubernetes" workflow once the new Serving
revision has rolled out. It only depends on the ``mlflow`` package so it can
run on the deploy runner without the full project requirements.

Environment variables:
    APPROVED_PIPELINE_RUN_ID        pipeline run id approved in the IHM (required)
    APPROVED_MODEL_VERSION          MLflow registered model version (required)
    MLFLOW_TRACKING_URI             tracking server (default http://127.0.0.1:5000)
    MLFLOW_MODEL_NAME               registered model (default BreastCancerRandomForest)
    MLFLOW_MODEL_ALIAS              alias to move (default champion)
    RELEASE_AGENT_MLFLOW_USERNAME   Release Agent basic-auth user (alias writes
    RELEASE_AGENT_MLFLOW_PASSWORD   are restricted to this user on the server)
    PROMOTION_STATE_FILE            optional: where to write the version the alias
                                    pointed to before promotion ("" if none)

Restore mode (used by the workflow to undo a failed release):
    python scripts/promote_mlflow_model.py --restore
    RESTORE_MODEL_VERSION=<previous version>  -> alias points back to it
    RESTORE_MODEL_VERSION=""                  -> alias is removed (first release)
"""

from __future__ import annotations

import os
import re
import sys

RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,63}$")
VERSION_PATTERN = re.compile(r"^[0-9]{1,20}$")


def _required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise SystemExit(f"::error::{name} is required.")
    return value


def read_inputs(env=None) -> dict:
    env = os.environ if env is None else env
    run_id = (env.get("APPROVED_PIPELINE_RUN_ID") or "").strip()
    version = (env.get("APPROVED_MODEL_VERSION") or "").strip()
    if not RUN_ID_PATTERN.match(run_id):
        raise ValueError("Invalid APPROVED_PIPELINE_RUN_ID.")
    if not VERSION_PATTERN.match(version):
        raise ValueError("Invalid APPROVED_MODEL_VERSION.")
    return {
        "run_id": run_id,
        "version": version,
        "tracking_uri": (env.get("MLFLOW_TRACKING_URI") or "http://127.0.0.1:5000").strip(),
        "model_name": (env.get("MLFLOW_MODEL_NAME") or "BreastCancerRandomForest").strip(),
        "alias": (env.get("MLFLOW_MODEL_ALIAS") or "champion").strip(),
        "username": (env.get("RELEASE_AGENT_MLFLOW_USERNAME") or "").strip(),
        "password": env.get("RELEASE_AGENT_MLFLOW_PASSWORD") or "",
    }


def current_alias_version(client, model_name: str, alias: str):
    """Version the alias points to now, or None if the alias does not exist yet."""
    try:
        return str(client.get_model_version_by_alias(model_name, alias).version)
    except Exception as exc:  # MLflow raises RESOURCE_DOES_NOT_EXIST / 404
        if "RESOURCE_DOES_NOT_EXIST" in str(exc) or "not found" in str(exc).lower():
            return None
        raise


def restore(client, model_name: str, alias: str, previous_version) -> None:
    if previous_version:
        client.set_registered_model_alias(
            name=model_name, alias=alias, version=str(previous_version)
        )
    else:
        client.delete_registered_model_alias(name=model_name, alias=alias)


def promote(client, model_name: str, version: str, run_id: str, alias: str):
    """Check the version belongs to the approved pipeline run, then move the alias.

    Returns the version the alias pointed to before (None if it did not exist).
    """
    registered = client.get_model_version(model_name, version)
    run = client.get_run(registered.run_id)
    tagged_run_id = run.data.tags.get("pipeline_run_id")
    if tagged_run_id != run_id:
        raise ValueError(
            f"Model version {version} belongs to pipeline run {tagged_run_id!r}, "
            f"not to the approved run {run_id!r}."
        )
    previous = current_alias_version(client, model_name, alias)
    if previous == str(version):
        print(f"Alias '{alias}' already points to version {version}.")
        return previous
    client.set_registered_model_alias(name=model_name, alias=alias, version=version)
    if current_alias_version(client, model_name, alias) != str(version):
        restore(client, model_name, alias, previous)
        raise RuntimeError("MLflow did not retain the approved alias version.")
    return previous


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    restore_mode = "--restore" in argv
    env = dict(os.environ)
    if restore_mode:
        # Inputs are only used for credentials/model name in restore mode.
        env.setdefault("APPROVED_PIPELINE_RUN_ID", "restore")
        env.setdefault("APPROVED_MODEL_VERSION", "0")
    try:
        inputs = read_inputs(env)
    except ValueError as exc:
        print(f"::error::{exc}")
        return 1

    if not inputs["username"] or not inputs["password"]:
        print(
            "::error::RELEASE_AGENT_MLFLOW_USERNAME / RELEASE_AGENT_MLFLOW_PASSWORD "
            "must be set in the production environment secrets."
        )
        return 1

    # MLflow reads basic-auth credentials from these variables.
    os.environ.pop("MLFLOW_TRACKING_TOKEN", None)
    os.environ["MLFLOW_TRACKING_USERNAME"] = inputs["username"]
    os.environ["MLFLOW_TRACKING_PASSWORD"] = inputs["password"]

    import mlflow

    client = mlflow.MlflowClient(tracking_uri=inputs["tracking_uri"])

    if restore_mode:
        previous = os.getenv("RESTORE_MODEL_VERSION", "").strip()
        try:
            restore(client, inputs["model_name"], inputs["alias"], previous or None)
        except Exception as exc:
            print(f"::error::Could not restore the MLflow alias: {exc}")
            return 1
        print(
            f"Alias '{inputs['alias']}' restored to "
            f"{('version ' + previous) if previous else 'nothing (removed)'}."
        )
        return 0

    try:
        previous = promote(
            client,
            inputs["model_name"],
            inputs["version"],
            inputs["run_id"],
            inputs["alias"],
        )
    except Exception as exc:  # surface a readable annotation in Actions
        print(f"::error::MLflow promotion failed: {exc}")
        return 1

    state_file = os.getenv("PROMOTION_STATE_FILE", "").strip()
    if state_file:
        with open(state_file, "w", encoding="utf-8") as handle:
            handle.write(previous or "")

    print(
        f"Alias '{inputs['alias']}' of {inputs['model_name']} now points to "
        f"version {inputs['version']} (pipeline run {inputs['run_id']})."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
