"""Upload a labelled breast-cancer dataset to the configured S3 bucket."""
import argparse
from pathlib import Path
import re

import pandas as pd

from agents.data_agent.data_agent import DataAgent
from serving.schemas import FEATURE_NAMES


REQUIRED_COLUMNS = set(FEATURE_NAMES) | {"target", "diagnosis"}
KEY_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,254}\.csv", re.IGNORECASE)


def validate_dataset_input(csv_path: Path, object_key: str) -> str:
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise ValueError(f"Dataset not found: {csv_path}")
    if not KEY_PATTERN.fullmatch(object_key):
        raise ValueError("The S3 object key must be a relative CSV key.")
    if any(part in {"", ".", ".."} for part in object_key.split("/")):
        raise ValueError("The S3 object key contains an invalid path segment.")

    try:
        columns = list(pd.read_csv(csv_path, nrows=0).columns)
    except Exception as exc:
        raise ValueError(f"Could not read CSV header: {exc}") from exc

    if len(columns) != len(set(columns)):
        raise ValueError("The CSV contains duplicate column names.")
    missing = REQUIRED_COLUMNS - set(columns)
    extra = set(columns) - REQUIRED_COLUMNS
    if missing or extra:
        details = []
        if missing:
            details.append("missing: " + ", ".join(sorted(missing)))
        if extra:
            details.append("unexpected: " + ", ".join(sorted(extra)))
        raise ValueError(
            "CSV columns must match the serving schema (" + "; ".join(details) + ")."
        )
    return object_key


def upload_dataset(csv_path: Path, object_key: str | None = None, agent=None) -> str:
    csv_path = Path(csv_path)
    key = validate_dataset_input(csv_path, object_key or csv_path.name)
    data_agent = agent or DataAgent()
    if not data_agent.test_connection():
        raise RuntimeError("SeaweedFS is not reachable with the Data Agent credentials.")
    if not data_agent.upload_file(csv_path, key):
        raise RuntimeError(f"Could not upload dataset to S3 object {key}.")
    return key


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate and upload a labelled dataset to SeaweedFS."
    )
    parser.add_argument("csv_path", type=Path, help="Local CSV file")
    parser.add_argument(
        "--key",
        help="S3 object key (defaults to the CSV filename)",
    )
    args = parser.parse_args()
    print("Uploaded dataset as:", upload_dataset(args.csv_path, args.key))


if __name__ == "__main__":
    main()
