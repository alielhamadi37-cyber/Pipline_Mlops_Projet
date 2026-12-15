import argparse
import hashlib
import json
import math
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from config import Settings, get_settings


METRIC_NAMES = (
    "accuracy",
    "precision_malignant",
    "recall_malignant",
    "f1_malignant",
)


def _read_agentic_metrics(qa_report):
    metric_results = qa_report.get("metric_validation", {}).get("metrics", {})
    missing = [name for name in METRIC_NAMES if name not in metric_results]
    if missing:
        raise ValueError(
            "Le rapport QA agentique ne contient pas les métriques requises : "
            + ", ".join(missing)
        )

    metrics = {
        name: float(metric_results[name]["value"])
        for name in METRIC_NAMES
    }
    if any(not math.isfinite(value) for value in metrics.values()):
        raise ValueError("Le rapport QA agentique contient des métriques non finies.")
    return metrics


def run_classic_baseline(dataset_path: Path, settings: Settings):
    dataset = pd.read_csv(dataset_path)
    if dataset.empty or not {"target", "diagnosis"}.issubset(dataset.columns):
        raise ValueError(
            "Le dataset doit être non vide et contenir target et diagnosis."
        )

    excluded_columns = ["target", "diagnosis"]
    sensitive_feature = settings.fairness_sensitive_feature
    if sensitive_feature:
        if sensitive_feature in excluded_columns:
            raise ValueError(
                "La variable sensible ne peut pas être target ou diagnosis."
            )
        if sensitive_feature not in dataset.columns:
            raise ValueError(
                f"La variable sensible configurée est absente : {sensitive_feature}"
            )
        if dataset[sensitive_feature].isna().any():
            raise ValueError(
                f"La variable sensible contient des valeurs manquantes : "
                f"{sensitive_feature}"
            )
        excluded_columns.append(sensitive_feature)

    features = dataset.drop(columns=excluded_columns)
    target = dataset["target"]
    if features.empty or features.isna().any().any() or target.isna().any():
        raise ValueError("Les données du baseline doivent être complètes.")

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=settings.test_size,
        random_state=settings.random_state,
        stratify=target,
    )
    model = RandomForestClassifier(
        n_estimators=settings.n_estimators,
        max_depth=settings.max_depth,
        random_state=settings.random_state,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    return {
        "metrics": {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision_malignant": float(
                precision_score(y_test, predictions, pos_label=0, zero_division=0)
            ),
            "recall_malignant": float(
                recall_score(y_test, predictions, pos_label=0, zero_division=0)
            ),
            "f1_malignant": float(
                f1_score(y_test, predictions, pos_label=0, zero_division=0)
            ),
        },
        "test_rows": int(len(y_test)),
        "feature_count": int(features.shape[1]),
    }


def build_comparison(qa_report, dataset_path: Path, settings: Settings):
    if qa_report.get("status") != "PASS":
        raise ValueError("La comparaison exige un rapport QA agentique au statut PASS.")

    agentic_metrics = _read_agentic_metrics(qa_report)
    dataset_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    expected_hash = qa_report.get("metric_validation", {}).get("dataset_sha256")
    if expected_hash and expected_hash != dataset_hash:
        raise ValueError(
            "Le SHA-256 du dataset ne correspond pas au rapport QA agentique."
        )

    classic = run_classic_baseline(dataset_path, settings)
    deltas = {
        name: classic["metrics"][name] - agentic_metrics[name]
        for name in METRIC_NAMES
    }
    metrics_match = all(
        math.isclose(deltas[name], 0.0, rel_tol=0.0, abs_tol=1e-12)
        for name in METRIC_NAMES
    )

    return {
        "comparison_method": (
            "Same cleaned dataset, stratified split, random seed, "
            "RandomForest parameters, and held-out metrics."
        ),
        "dataset": {
            "path": str(dataset_path),
            "sha256": dataset_hash,
        },
        "training_setup": {
            "model": "RandomForestClassifier",
            "parameters": {
                "n_estimators": settings.n_estimators,
                "max_depth": settings.max_depth,
                "random_state": settings.random_state,
            },
            "test_size": settings.test_size,
            "stratified_split": True,
        },
        "agentic": {
            "run_id": qa_report.get("run_id"),
            "quality_gate": qa_report["status"],
            "metrics": agentic_metrics,
            "robustness": qa_report.get("robustness", {}).get("status"),
            "fairness": qa_report.get("fairness", {}).get("status"),
            "drift": qa_report.get("drift", {}).get("status"),
        },
        "non_agentic": {
            "method": "Direct scikit-learn training and evaluation",
            "metrics": classic["metrics"],
            "test_rows": classic["test_rows"],
            "feature_count": classic["feature_count"],
        },
        "delta_non_agentic_minus_agentic": deltas,
        "metrics_match": metrics_match,
        "scope_note": (
            "This experiment compares predictive metrics under matched training "
            "conditions. It does not benchmark end-to-end execution time or "
            "claim that agent orchestration improves model accuracy."
        ),
    }


def main(argv=None):
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Compare the agentic model run with a direct scikit-learn baseline."
    )
    parser.add_argument(
        "--qa-report",
        type=Path,
        default=settings.reports_dir / "qa_report.json",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=settings.cleaned_data_path,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.reports_dir / "agentic_vs_non_agentic.json",
    )
    args = parser.parse_args(argv)

    with args.qa_report.open(encoding="utf-8") as file:
        qa_report = json.load(file)
    if not args.dataset.is_file():
        raise FileNotFoundError(f"Dataset introuvable : {args.dataset}")

    comparison = build_comparison(qa_report, args.dataset, settings)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Rapport de comparaison écrit : {args.output}")
    print(f"Métriques identiques : {comparison['metrics_match']}")


if __name__ == "__main__":
    main()
