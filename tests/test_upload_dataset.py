from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from scripts.upload_dataset import REQUIRED_COLUMNS, upload_dataset, validate_dataset_input


def _write_schema_csv(path: Path):
    pd.DataFrame(columns=sorted(REQUIRED_COLUMNS)).to_csv(path, index=False)


def test_validate_dataset_requires_serving_schema(tmp_path):
    path = tmp_path / "candidate.csv"
    _write_schema_csv(path)

    assert validate_dataset_input(path, "incoming/candidate.csv") == "incoming/candidate.csv"

    with pytest.raises(ValueError, match="relative CSV key"):
        validate_dataset_input(path, "../candidate.csv")


def test_validate_dataset_rejects_wrong_columns(tmp_path):
    path = tmp_path / "candidate.csv"
    pd.DataFrame({"target": [0], "diagnosis": ["benign"]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="CSV columns must match"):
        validate_dataset_input(path, "candidate.csv")


def test_upload_dataset_uses_data_agent(tmp_path):
    path = tmp_path / "candidate.csv"
    _write_schema_csv(path)
    agent = MagicMock()
    agent.test_connection.return_value = True
    agent.upload_file.return_value = True

    key = upload_dataset(path, "new/candidate.csv", agent=agent)

    assert key == "new/candidate.csv"
    agent.upload_file.assert_called_once_with(path, "new/candidate.csv")
