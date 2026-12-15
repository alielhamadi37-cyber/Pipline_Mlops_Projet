from contextlib import contextmanager
from dataclasses import dataclass, field
import os
from pathlib import Path
from threading import RLock
from typing import Dict, Iterator, List, Optional, Tuple

from dotenv import load_dotenv


load_dotenv()

DEFAULT_CORS_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]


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


def _get_optional_str(name: str) -> Optional[str]:
    raw = os.getenv(name)
    if raw is None:
        return None
    cleaned = raw.strip()
    return cleaned or None


def _parse_cors_origins(raw: Optional[str]) -> List[str]:
    if raw is None or not raw.strip():
        return list(DEFAULT_CORS_ORIGINS)
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    if any(origin == "*" for origin in origins):
        raise ValueError(
            "CORS_ALLOWED_ORIGINS ne doit pas contenir le wildcard '*'."
        )
    if not origins:
        return list(DEFAULT_CORS_ORIGINS)
    return origins


@dataclass
class Settings:
    """Configuration centralisée du pipeline et de l'API MLOps."""

    # Stockage S3 / SeaweedFS (aucun secret codé en dur)
    s3_endpoint_url: str = field(
        default_factory=lambda: os.getenv("S3_ENDPOINT_URL", "http://localhost:8333")
    )
    aws_default_region: str = field(
        default_factory=lambda: os.getenv("AWS_DEFAULT_REGION", "us-east-1")
    )
    s3_bucket: str = field(
        default_factory=lambda: os.getenv("S3_BUCKET", "mlops-datasets")
    )
    mlflow_artifacts_bucket: str = field(
        default_factory=lambda: os.getenv(
            "MLFLOW_ARTIFACTS_BUCKET", "mlflow-artifacts"
        )
    )

    # Identifiants S3 dédiés à chaque composant, sans identifiant global de secours.
    data_agent_aws_access_key_id: Optional[str] = field(
        default_factory=lambda: _get_optional_str("DATA_AGENT_AWS_ACCESS_KEY_ID")
    )
    data_agent_aws_secret_access_key: Optional[str] = field(
        default_factory=lambda: _get_optional_str("DATA_AGENT_AWS_SECRET_ACCESS_KEY")
    )
    serving_aws_access_key_id: Optional[str] = field(
        default_factory=lambda: _get_optional_str("SERVING_AWS_ACCESS_KEY_ID")
    )
    serving_aws_secret_access_key: Optional[str] = field(
        default_factory=lambda: _get_optional_str("SERVING_AWS_SECRET_ACCESS_KEY")
    )

    # Identifiants Basic Auth MLflow séparés par composant.
    training_agent_mlflow_username: Optional[str] = field(
        default_factory=lambda: _get_optional_str("TRAINING_AGENT_MLFLOW_USERNAME")
    )
    training_agent_mlflow_password: Optional[str] = field(
        default_factory=lambda: _get_optional_str("TRAINING_AGENT_MLFLOW_PASSWORD")
    )
    validation_agent_mlflow_username: Optional[str] = field(
        default_factory=lambda: _get_optional_str("VALIDATION_AGENT_MLFLOW_USERNAME")
    )
    validation_agent_mlflow_password: Optional[str] = field(
        default_factory=lambda: _get_optional_str("VALIDATION_AGENT_MLFLOW_PASSWORD")
    )
    serving_mlflow_username: Optional[str] = field(
        default_factory=lambda: _get_optional_str("SERVING_MLFLOW_USERNAME")
    )
    serving_mlflow_password: Optional[str] = field(
        default_factory=lambda: _get_optional_str("SERVING_MLFLOW_PASSWORD")
    )
    release_agent_mlflow_username: Optional[str] = field(
        default_factory=lambda: _get_optional_str("RELEASE_AGENT_MLFLOW_USERNAME")
    )
    release_agent_mlflow_password: Optional[str] = field(
        default_factory=lambda: _get_optional_str("RELEASE_AGENT_MLFLOW_PASSWORD")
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
    robustness_thresholds: Dict[str, float] = field(
        default_factory=lambda: {
            "prediction_agreement_min": _get_float(
                "ROBUSTNESS_PREDICTION_AGREEMENT_MIN", 0.95
            ),
            "probability_mae_max": _get_float(
                "ROBUSTNESS_PROBABILITY_MAE_MAX", 0.05
            ),
            "metric_degradation_max": _get_float(
                "ROBUSTNESS_METRIC_DEGRADATION_MAX", 0.05
            ),
            "extreme_prediction_agreement_min": _get_float(
                "ROBUSTNESS_EXTREME_PREDICTION_AGREEMENT_MIN", 0.60
            ),
        }
    )
    fairness_required: bool = field(
        default_factory=lambda: _get_bool("FAIRNESS_REQUIRED", False)
    )
    fairness_sensitive_feature: Optional[str] = field(
        default_factory=lambda: _get_optional_str("FAIRNESS_SENSITIVE_FEATURE")
    )
    fairness_min_group_size: int = field(
        default_factory=lambda: _get_int("FAIRNESS_MIN_GROUP_SIZE", 10)
    )
    fairness_demographic_parity_max: float = field(
        default_factory=lambda: _get_float("FAIRNESS_DEMOGRAPHIC_PARITY_MAX", 0.10)
    )
    fairness_equalized_odds_max: float = field(
        default_factory=lambda: _get_float("FAIRNESS_EQUALIZED_ODDS_MAX", 0.10)
    )
    drift_reference_data_path: Optional[Path] = field(
        default_factory=lambda: (
            Path(value)
            if (value := _get_optional_str("DRIFT_REFERENCE_DATA_PATH"))
            else None
        )
    )
    drift_share_threshold: float = field(
        default_factory=lambda: _get_float("DRIFT_SHARE_THRESHOLD", 0.30)
    )
    drift_required: bool = field(
        default_factory=lambda: _get_bool("DRIFT_REQUIRED", False)
    )
    human_approval_required: bool = field(
        default_factory=lambda: _get_bool("HUMAN_APPROVAL_REQUIRED", True)
    )
    pipeline_report_sync_token: Optional[str] = field(
        default_factory=lambda: _get_optional_str("PIPELINE_REPORT_SYNC_TOKEN")
    )
    approval_api_token: Optional[str] = field(
        default_factory=lambda: _get_optional_str("APPROVAL_API_TOKEN")
    )
    approval_signing_key: Optional[str] = field(
        default_factory=lambda: _get_optional_str("APPROVAL_SIGNING_KEY")
    )
    github_release_token: Optional[str] = field(
        default_factory=lambda: _get_optional_str("GITHUB_RELEASE_TOKEN")
    )
    github_release_repository: Optional[str] = field(
        default_factory=lambda: _get_optional_str("GITHUB_RELEASE_REPOSITORY")
    )
    github_release_ref: str = field(
        default_factory=lambda: os.getenv("GITHUB_RELEASE_REF", "main").strip()
    )
    github_release_workflow: str = field(
        default_factory=lambda: os.getenv(
            "GITHUB_RELEASE_WORKFLOW", "release.yml"
        ).strip()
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
    mlflow_model_version: Optional[str] = field(
        default_factory=lambda: _get_optional_str("MLFLOW_MODEL_VERSION")
    )

    # Serving FastAPI & CORS
    serving_host: str = field(
        default_factory=lambda: os.getenv("SERVING_HOST", "0.0.0.0")
    )
    serving_port: int = field(
        default_factory=lambda: _get_int("SERVING_PORT", 8000)
    )
    allow_local_model_fallback: bool = field(
        default_factory=lambda: _get_bool("ALLOW_LOCAL_MODEL_FALLBACK", False)
    )
    cors_allowed_origins: List[str] = field(
        default_factory=lambda: _parse_cors_origins(os.getenv("CORS_ALLOWED_ORIGINS"))
    )

    # Traçabilité / exécution
    pipeline_author: Optional[str] = field(
        default_factory=lambda: _get_optional_str("PIPELINE_AUTHOR")
    )

    def __post_init__(self) -> None:
        if any(origin == "*" for origin in self.cors_allowed_origins):
            raise ValueError(
                "cors_allowed_origins ne doit pas contenir le wildcard '*'."
            )

    def resolve_s3_credentials(self, component: str = "default") -> Tuple[str, str]:
        """Résout les identifiants S3 dédiés au composant, sans fallback partagé."""
        credentials = {
            "data_agent": (
                self.data_agent_aws_access_key_id,
                self.data_agent_aws_secret_access_key,
            ),
            "serving": (
                self.serving_aws_access_key_id,
                self.serving_aws_secret_access_key,
            ),
        }
        if component not in credentials:
            raise ValueError(f"Composant S3 inconnu : {component}")
        key, secret = credentials[component]
        if not key or not secret:
            raise ValueError(
                f"Identifiants S3 manquants pour {component} : configurez "
                "les variables dédiées dans .env."
            )
        return key, secret

    def resolve_mlflow_credentials(
        self,
        component: str,
    ) -> Tuple[Optional[str], Optional[str]]:
        """Retourne les identifiants MLflow du composant, ou refuse une paire incomplète."""
        mapping = {
            "training_agent": (
                self.training_agent_mlflow_username,
                self.training_agent_mlflow_password,
            ),
            "validation_agent": (
                self.validation_agent_mlflow_username,
                self.validation_agent_mlflow_password,
            ),
            "serving": (self.serving_mlflow_username, self.serving_mlflow_password),
            "release_agent": (
                self.release_agent_mlflow_username,
                self.release_agent_mlflow_password,
            ),
        }
        if component not in mapping:
            raise ValueError(f"Composant MLflow inconnu : {component}")
        username, password = mapping[component]
        if bool(username) != bool(password):
            raise ValueError(
                f"Identifiants MLflow incomplets pour {component} : "
                "le nom d'utilisateur et le mot de passe doivent être configurés ensemble."
            )
        return username, password


_MLFLOW_AUTH_LOCK = RLock()


@contextmanager
def mlflow_auth_context(settings: Settings, component: str) -> Iterator[None]:
    """Applique les identifiants MLflow du composant pendant son appel réseau."""
    username, password = settings.resolve_mlflow_credentials(component)
    with _MLFLOW_AUTH_LOCK:
        previous = {
            key: os.environ.get(key)
            for key in (
                "MLFLOW_TRACKING_USERNAME",
                "MLFLOW_TRACKING_PASSWORD",
                "MLFLOW_TRACKING_TOKEN",
            )
        }
        try:
            os.environ.pop("MLFLOW_TRACKING_TOKEN", None)
            if username and password:
                os.environ["MLFLOW_TRACKING_USERNAME"] = username
                os.environ["MLFLOW_TRACKING_PASSWORD"] = password
            else:
                os.environ.pop("MLFLOW_TRACKING_USERNAME", None)
                os.environ.pop("MLFLOW_TRACKING_PASSWORD", None)
            yield
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def get_settings() -> Settings:
    """Retourne une instance Settings lue depuis les variables d'environnement."""
    load_dotenv()
    return Settings()
