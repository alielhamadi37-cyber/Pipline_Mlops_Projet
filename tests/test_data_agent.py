import hashlib
import io
from unittest.mock import MagicMock

import pytest

from agents.data_agent.data_agent import DataAgent


@pytest.fixture
def fake_s3():
    return MagicMock()


@pytest.fixture
def agent(fake_s3):
    return DataAgent(bucket_name="mlops-datasets", s3_client=fake_s3)


def test_test_connection_success(agent, fake_s3):
    fake_s3.list_buckets.return_value = {
        "Buckets": [{"Name": "mlops-datasets"}, {"Name": "other"}]
    }
    assert agent.test_connection() is True


def test_test_connection_missing_bucket(agent, fake_s3):
    fake_s3.list_buckets.return_value = {"Buckets": [{"Name": "other"}]}
    assert agent.test_connection() is False


def test_test_connection_exception(agent, fake_s3):
    fake_s3.list_buckets.side_effect = RuntimeError("connection refused")
    assert agent.test_connection() is False


def test_calculate_sha256(agent, tmp_path):
    sample = tmp_path / "sample.csv"
    content = b"a,b\n1,2\n"
    sample.write_bytes(content)

    expected = hashlib.sha256(content).hexdigest()
    assert agent.calculate_sha256(sample) == expected


def test_calculate_sha256_missing_file(agent, tmp_path):
    with pytest.raises(FileNotFoundError):
        agent.calculate_sha256(tmp_path / "does_not_exist.csv")


def test_upload_file_attaches_sha256_metadata(agent, fake_s3, tmp_path):
    file_path = tmp_path / "data.csv"
    content = b"col1,col2\n10,20\n"
    file_path.write_bytes(content)
    expected_hash = hashlib.sha256(content).hexdigest()

    assert agent.upload_file(file_path, object_name="custom/key.csv") is True
    fake_s3.put_object.assert_called_once()
    kwargs = fake_s3.put_object.call_args.kwargs
    assert kwargs["Bucket"] == "mlops-datasets"
    assert kwargs["Key"] == "custom/key.csv"
    assert kwargs["Metadata"] == {"sha256": expected_hash}


def test_upload_file_missing_returns_false(agent, fake_s3, tmp_path):
    assert agent.upload_file(tmp_path / "missing.csv") is False
    fake_s3.put_object.assert_not_called()


def test_download_file_success(agent, fake_s3, tmp_path):
    dest = tmp_path / "nested" / "downloaded.csv"
    fake_s3.get_object.return_value = {"Body": io.BytesIO(b"a,b\n1,2\n")}
    assert agent.download_file("breast_cancer.csv", dest) is True
    assert dest.read_bytes() == b"a,b\n1,2\n"
    assert not dest.with_name(dest.name + ".part").exists()
    fake_s3.get_object.assert_called_once_with(
        Bucket="mlops-datasets",
        Key="breast_cancer.csv",
    )


def test_download_file_error_returns_false(agent, fake_s3, tmp_path):
    fake_s3.get_object.side_effect = RuntimeError("404")
    assert agent.download_file("missing.csv", tmp_path / "out.csv") is False
    assert not (tmp_path / "out.csv").exists()


def test_verify_file_integrity_match(agent, fake_s3, tmp_path):
    local_file = tmp_path / "verified.csv"
    content = b"x,y\n1,0\n"
    local_file.write_bytes(content)
    expected_hash = hashlib.sha256(content).hexdigest()

    fake_s3.head_object.return_value = {"Metadata": {"sha256": expected_hash}}
    assert agent.verify_file_integrity("obj.csv", local_file) is True


def test_verify_file_integrity_mismatch(agent, fake_s3, tmp_path):
    local_file = tmp_path / "tampered.csv"
    local_file.write_bytes(b"corrupted")

    fake_s3.head_object.return_value = {"Metadata": {"sha256": "0" * 64}}
    assert agent.verify_file_integrity("obj.csv", local_file) is False


def test_verify_file_integrity_missing_metadata(agent, fake_s3, tmp_path):
    local_file = tmp_path / "file.csv"
    local_file.write_bytes(b"abc")

    fake_s3.head_object.return_value = {"Metadata": {}}
    assert agent.verify_file_integrity("obj.csv", local_file) is False


def test_download_and_verify_file_success(agent, fake_s3, tmp_path):
    dest = tmp_path / "checked.csv"
    content = b"f1,target\n1.0,0\n"
    expected_hash = hashlib.sha256(content).hexdigest()

    fake_s3.get_object.return_value = {"Body": io.BytesIO(content)}
    fake_s3.head_object.return_value = {"Metadata": {"sha256": expected_hash}}

    assert agent.download_and_verify_file("obj.csv", dest) is True
