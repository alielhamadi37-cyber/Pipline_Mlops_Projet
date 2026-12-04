import json

import numpy as np
import pandas as pd

from agents.data_agent.data_quality import DataQuality


def _create_dirty_csv(path):
    df = pd.DataFrame(
        {
            "mean radius": [10.0, 12.0, 12.0, np.inf, 14.0, 200.0, 11.0],
            "mean texture": [15.0, np.nan, np.nan, 18.0, 19.0, 20.0, 16.0],
            "empty_col": [np.nan] * 7,
            "constant_col": [42] * 7,
            "target": [0, 1, 1, 0, 1, 0, np.nan],
            "diagnosis": [
                " malignant ",
                "benign",
                "benign",
                "malignant",
                "benign",
                "malignant",
                "benign",
            ],
        }
    )
    df.to_csv(path, index=False)


def test_data_quality_pipeline_cleans_and_validates(tmp_path):
    raw_csv = tmp_path / "raw.csv"
    output_dir = tmp_path / "processed"
    _create_dirty_csv(raw_csv)

    dq = DataQuality(
        file_path=str(raw_csv),
        target_columns=["target", "diagnosis"],
        output_dir=output_dir,
    )
    dq.run(outlier_method="none")

    cleaned_file = output_dir / "breast_cancer_cleaned.csv"
    report_file = output_dir / "quality_report.json"

    assert cleaned_file.is_file()
    assert report_file.is_file()

    assert dq.report["validation"]["valid"] is True
    assert dq.report["validation"]["great_expectations"] is True
    assert dq.report["validation"]["missing_values"] == 0
    assert dq.report["validation"]["duplicates"] == 0

    cleaned_df = pd.read_csv(cleaned_file)
    assert "empty_col" not in cleaned_df.columns
    assert "constant_col" not in cleaned_df.columns
    # Ligne avec target manquante supprimée + doublon supprimé => 5 lignes
    assert len(cleaned_df) == 5
    assert set(cleaned_df["diagnosis"].unique()).issubset({"malignant", "benign"})

    report_data = json.loads(report_file.read_text(encoding="utf-8"))
    assert report_data["actions"]["infinite_values"] >= 1
    assert np.isfinite(cleaned_df.select_dtypes(include=np.number)).all().all()
    assert "empty_col" in report_data["actions"]["empty_columns_removed"]
    assert "constant_col" in report_data["actions"]["constant_columns_removed"]


def test_data_quality_outlier_capping(tmp_path):
    raw_csv = tmp_path / "outliers.csv"
    output_dir = tmp_path / "processed"
    df = pd.DataFrame(
        {
            "f1": [10.0, 11.0, 12.0, 13.0, 12.5, 500.0],
            "target": [0, 1, 0, 1, 0, 1],
            "diagnosis": ["malignant", "benign", "malignant", "benign", "malignant", "benign"],
        }
    )
    df.to_csv(raw_csv, index=False)

    dq = DataQuality(file_path=str(raw_csv), output_dir=output_dir)
    dq.run(outlier_method="cap")

    assert dq.report["actions"]["outliers_capped"].get("f1") == 1
    assert dq.df["f1"].max() < 500.0


def test_data_quality_rejects_invalid_target_values(tmp_path):
    raw_csv = tmp_path / "invalid.csv"
    output_dir = tmp_path / "processed"
    df = pd.DataFrame(
        {
            "f1": [1.0, 2.0],
            "target": [0, 99],
            "diagnosis": ["malignant", "unknown_label"],
        }
    )
    df.to_csv(raw_csv, index=False)

    dq = DataQuality(file_path=str(raw_csv), output_dir=output_dir)
    dq.run(outlier_method="none")

    assert dq.report["validation"]["great_expectations"] is False
    assert dq.report["validation"]["valid"] is False
