from types import SimpleNamespace

import pytest

from scripts import promote_mlflow_model as promote_script


class FakeClient:
    def __init__(self, pipeline_run_id):
        self.pipeline_run_id = pipeline_run_id
        self.alias_calls = []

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
