from types import SimpleNamespace

import pytest

from scripts import promote_mlflow_model as promote_script


class FakeClient:
    def __init__(self, pipeline_run_id, current_version=None):
        self.pipeline_run_id = pipeline_run_id
        self.current_version = current_version
        self.alias_calls = []
        self.deleted = []

    def get_model_version_by_alias(self, name, alias):
        if self.alias_calls:
            return SimpleNamespace(version=self.alias_calls[-1][2])
        if self.current_version is None:
            raise Exception("RESOURCE_DOES_NOT_EXIST: alias not found")
        return SimpleNamespace(version=self.current_version)

    def delete_registered_model_alias(self, name, alias):
        self.deleted.append((name, alias))

    def get_model_version(self, name, version):
        return SimpleNamespace(run_id="mlflow-run-1", name=name, version=version)

    def get_run(self, run_id):
        return SimpleNamespace(
            data=SimpleNamespace(tags={"pipeline_run_id": self.pipeline_run_id})
        )

    def set_registered_model_alias(self, name, alias, version):
        self.alias_calls.append((name, alias, version))


def test_promote_sets_alias_for_matching_run():
    client = FakeClient("run_20261215_133738_37181402")
    promote_script.promote(
        client, "BreastCancerRandomForest", "16", "run_20261215_133738_37181402", "champion"
    )
    assert client.alias_calls == [("BreastCancerRandomForest", "champion", "16")]


def test_promote_refuses_version_from_another_run():
    client = FakeClient("some_other_run")
    with pytest.raises(ValueError):
        promote_script.promote(
            client, "BreastCancerRandomForest", "16", "run_approved", "champion"
        )
    assert client.alias_calls == []


@pytest.mark.parametrize(
    "run_id,version",
    [("bad id; rm -rf /", "16"), ("run_ok", "16a"), ("", "16"), ("run_ok", "")],
)
def test_read_inputs_rejects_invalid_values(run_id, version):
    with pytest.raises(ValueError):
        promote_script.read_inputs(
            {"APPROVED_PIPELINE_RUN_ID": run_id, "APPROVED_MODEL_VERSION": version}
        )


def test_read_inputs_defaults():
    inputs = promote_script.read_inputs(
        {"APPROVED_PIPELINE_RUN_ID": "run_ok", "APPROVED_MODEL_VERSION": "16"}
    )
    assert inputs["alias"] == "champion"
    assert inputs["model_name"] == "BreastCancerRandomForest"


def test_promote_returns_previous_alias_version():
    client = FakeClient("run_ok", current_version="15")
    previous = promote_script.promote(client, "M", "16", "run_ok", "champion")
    assert previous == "15"


def test_promote_is_idempotent():
    client = FakeClient("run_ok", current_version="16")
    promote_script.promote(client, "M", "16", "run_ok", "champion")
    assert client.alias_calls == []


def test_promote_first_release_has_no_previous_version():
    client = FakeClient("run_ok")
    assert promote_script.promote(client, "M", "16", "run_ok", "champion") is None


def test_restore_points_alias_back_or_removes_it():
    client = FakeClient("run_ok")
    promote_script.restore(client, "M", "champion", "15")
    assert client.alias_calls == [("M", "champion", "15")]
    promote_script.restore(client, "M", "champion", None)
    assert client.deleted == [("M", "champion")]
