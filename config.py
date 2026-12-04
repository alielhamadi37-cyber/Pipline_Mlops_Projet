from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Dict

from dotenv import load_dotenv


load_dotenv()


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    return float(raw)


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    return int(raw)


@dataclass
class Settings:
    """Configuration centralisée du pipeline et de l'API MLOps."""

    # Stockage S3 / SeaweedFS
    s3_endpoint_url: str = field(
        default_factory=lambda: os.getenv("S3_ENDPOINT_URL", "http://localhost:8333")
    )
    aws_access_key_id: str = field(
        default_factory=lambda: os.getenv("AWS_ACCESS_KEY_ID", "admin")
    )
    aws_secret_access_key: str = field(
        default_factory=lambda: os.getenv("AWS_SECRET_ACCESS_KEY", "secret")
    )
    aws_default_region: str = field(
        default_factory=lambda: os.getenv("AWS_DEFAULT_REGION", "us-east-1")
    )
    s3_bucket: str = field(
        default_factory=lambda: os.getenv("S3_BUCKET", "mlops-datasets")
    )

    # Chemins locaux des données, modèles et rapports
    raw_dataset_name: str = field(
        default_factory=lambda: os.getenv("RAW_DATASET_NAME", "breast_cancer.csv")
    )
    raw_data_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("RAW_DATA_PATH", "data/raw/breast_cancer_downloaded.csv")
        )
    )
    cleaned_data_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("CLEANED_DATA_PATH", "data/processed/breast_cancer_cleaned.csv")
        )
    )
    quality_report_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("QUALITY_REPORT_PATH", "data/processed/quality_report.json")
        )
    )
    manifest_dir: Path = field(
        default_factory=lambda: Path(os.getenv("MANIFEST_DIR", "data/processed"))
    )
    verification_path: Path = field(
        default_factory=lambda: Path(
            os.getenv(
                "VERIFICATION_PATH",
                "data/processed/verification/breast_cancer_downloaded.csv",
            )
        )
    )
    models_dir: Path = field(
        default_factory=lambda: Path(os.getenv("MODELS_DIR", "models"))
    )
    model_local_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("MODEL_LOCAL_PATH", "models/random_forest.joblib")
        )
    )
    reports_dir: Path = field(
        default_factory=lambda: Path(os.getenv("REPORTS_DIR", "reports"))
    )
    validation_report_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("VALIDATION_REPORT_PATH", "reports/validation_report.json")
        )
    )

    # Paramètres d'entraînement
    n_estimators: int = field(
        default_factory=lambda: _get_int("MODEL_N_ESTIMATORS", 100)
    )
    max_depth: int = field(
        default_factory=lambda: _get_int("MODEL_MAX_DEPTH", 5)
    )
    random_state: int = field(
        default_factory=lambda: _get_int("MODEL_RANDOM_STATE", 42)
    )
    test_size: float = field(
        default_factory=lambda: _get_float("MODEL_TEST_SIZE", 0.2)
    )

    # Seuils de validation
    validation_thresholds: Dict[str, float] = field(
        default_factory=lambda: {
            "accuracy": _get_float("VALIDATION_THRESHOLD_ACCURACY", 0.90),
            "precision_malignant": _get_float("VALIDATION_THRESHOLD_PRECISION", 0.90),
            "recall_malignant": _get_float("VALIDATION_THRESHOLD_RECALL", 0.90),
            "f1_malignant": _get_float("VALIDATION_THRESHOLD_F1", 0.90),
        }
    )

    # MLflow Tracking & Model Registry
    mlflow_tracking_uri: str = field(
        default_factory=lambda: os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    )
    mlflow_experiment_name: str = field(
        default_factory=lambda: os.getenv(
            "MLFLOW_EXPERIMENT_NAME", "Breast_Cancer_Classification"
        )
    )
    mlflow_model_name: str = field(
        default_factory=lambda: os.getenv(
            "MLFLOW_MODEL_NAME", "BreastCancerRandomForest"
        )
    )
    mlflow_model_alias: str = field(
        default_factory=lambda: os.getenv("MLFLOW_MODEL_ALIAS", "champion")
    )

    # Serving FastAPI
    serving_host: str = field(
        default_factory=lambda: os.getenv("SERVING_HOST", "0.0.0.0")
    )
    serving_port: int = field(
        default_factory=lambda: _get_int("SERVING_PORT", 8000)
    )
    allow_local_model_fallback: bool = field(
        default_factory=lambda: _get_bool("ALLOW_LOCAL_MODEL_FALLBACK", True)
    )


def get_settings() -> Settings:
    """Retourne une instance Settings lue depuis les variables d'environnement."""
    load_dotenv()
    return Settings()
