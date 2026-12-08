import pandas as pd
import pytest

from agents.training_agent.training_agent import TrainingAgent
from config import Settings
from scripts.compare_agentic_non_agentic import (
    build_comparison,
    run_classic_baseline,
)


def test_classic_baseline_matches_training_agent_metrics(tmp_path):
    targets = [0, 1] * 40
    dataset = pd.DataFrame(
        {
            "target": targets,
            "diagnosis": ["M" if target == 0 else "B" for target in targets],
            "feature_a": [target * 2 + index % 5 for index, target in enumerate(targets)],
            "feature_b": [index % 7 for index in range(len(targets))],
        }
    )
    dataset_path = tmp_path / "cleaned.csv"
    dataset.to_csv(dataset_path, index=False)
    settings = Settings(
        cleaned_data_path=dataset_path,
        model_local_path=tmp_path / "models" / "model.joblib",
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
        test_size=0.25,
        random_state=19,
        n_estimators=30,
        max_depth=4,
    )

    agent = TrainingAgent(settings=settings)
    assert agent.load_dataset()
    assert agent.prepare_data()
    assert agent.split_data()
    assert agent.train_model()
    assert agent.evaluate_model()

    baseline = run_classic_baseline(dataset_path, settings)

    assert baseline["test_rows"] == len(agent.y_test)
    assert baseline["feature_count"] == agent.X.shape[1]
    assert baseline["metrics"] == agent.metrics


def test_comparison_rejects_a_different_dataset_hash(tmp_path):
    dataset_path = tmp_path / "cleaned.csv"
    dataset_path.write_text("target,diagnosis,feature\n0,M,1\n", encoding="utf-8")
    qa_report = {
        "status": "PASS",
        "metric_validation": {
            "dataset_sha256": "not-the-current-dataset",
            "metrics": {
                name: {"value": 0.95}
                for name in (
                    "accuracy",
                    "precision_malignant",
                    "recall_malignant",
                    "f1_malignant",
                )
            },
        },
    }

    with pytest.raises(ValueError, match="SHA-256"):
        build_comparison(qa_report, dataset_path, Settings())
