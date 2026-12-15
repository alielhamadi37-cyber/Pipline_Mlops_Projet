from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd

from config import Settings, get_settings, mlflow_auth_context
from serving.schemas import FEATURE_NAMES

logger = logging.getLogger(__name__)

mlflow = None


@dataclass
class LoadedModel:
    model: Any
    source: str
    model_name: str
    model_alias: str
    version: Optional[str] = None
    run_id: Optional[str] = None
    uri: Optional[str] = None


class ModelRegistryLoader:
    """Charge l'alias approuvé de MLflow, avec fallback local optionnel hors approbation."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()

    def _get_mlflow(self):
        global mlflow
        if mlflow is None:
            import mlflow as _mlflow
            import mlflow.sklearn  # noqa: F401
            mlflow = _mlflow
        return mlflow

    def _load_from_mlflow(self) -> LoadedModel:
        mlf = self._get_mlflow()
        with mlflow_auth_context(self.settings, "serving"):
            mlf.set_tracking_uri(self.settings.mlflow_tracking_uri)

            model_name = self.settings.mlflow_model_name
            alias = self.settings.mlflow_model_alias
            if not alias:
                raise RuntimeError(
                    "Aucun alias MLflow configuré; le chargement implicite d'une version est interdit."
                )
            client = mlf.MlflowClient(tracking_uri=self.settings.mlflow_tracking_uri)

            try:
                if self.settings.mlflow_model_version:
                    version = self.settings.mlflow_model_version
                    mv = client.get_model_version(model_name, version)
                    uri = f"models:/{model_name}/{version}"
                else:
                    mv = client.get_model_version_by_alias(model_name, alias)
                    version = str(mv.version)
                    uri = f"models:/{model_name}@{alias}"
                run_id = mv.run_id
                model = mlf.sklearn.load_model(uri)
                return LoadedModel(
                    model=model,
                    source="mlflow_registry",
                    model_name=model_name,
                    model_alias=alias,
                    version=version,
                    run_id=run_id,
                    uri=uri,
                )
            except Exception as alias_err:
                logger.warning(
                    "Chargement de l'alias MLflow '%s' impossible: %s",
                    alias,
                    alias_err,
                )
                raise RuntimeError(
                    f"Impossible de charger l'alias MLflow approuvé '{model_name}@{alias}'. "
                    "Aucune autre version ne sera sélectionnée automatiquement."
                ) from alias_err

    def _load_from_local(self) -> LoadedModel:
        local_path = Path(self.settings.model_local_path)
        if not local_path.is_file():
            raise FileNotFoundError(f"Modèle local introuvable : {local_path}")

        model = joblib.load(local_path)
        return LoadedModel(
            model=model,
            source="local_joblib",
            model_name=self.settings.mlflow_model_name,
            model_alias=self.settings.mlflow_model_alias,
            version="local",
            run_id=None,
            uri=str(local_path),
        )

    def load(self) -> LoadedModel:
        try:
            loaded = self._load_from_mlflow()
            logger.info(
                "Modèle chargé depuis MLflow Model Registry (%s, version=%s).",
                loaded.uri,
                loaded.version,
            )
            return loaded
        except Exception as mlflow_err:
            logger.warning("MLflow Model Registry indisponible : %s", mlflow_err)
            if (
                not self.settings.allow_local_model_fallback
                or self.settings.human_approval_required
            ):
                raise RuntimeError(
                    f"Impossible de charger le modèle depuis MLflow : {mlflow_err}"
                ) from mlflow_err

            loaded = self._load_from_local()
            logger.info("Modèle chargé depuis le fallback local : %s", loaded.uri)
            return loaded


def predict_batch(
    loaded_model: LoadedModel,
    items: List[Dict[str, float]],
) -> List[Dict[str, Any]]:
    """Exécute la prédiction sur un lot d'observations ordonnées selon FEATURE_NAMES."""
    df = pd.DataFrame(items)[FEATURE_NAMES]
    preds = loaded_model.model.predict(df)

    has_proba = hasattr(loaded_model.model, "predict_proba")
    probas = loaded_model.model.predict_proba(df) if has_proba else None

    results: List[Dict[str, Any]] = []
    for idx, raw_pred in enumerate(preds):
        pred_int = int(raw_pred)
        diagnosis = "Malignant" if pred_int == 0 else "Benign"

        if probas is not None:
            p_malignant = float(probas[idx][0])
            p_benign = float(probas[idx][1])
        else:
            p_malignant = 1.0 if pred_int == 0 else 0.0
            p_benign = 1.0 - p_malignant

        results.append(
            {
                "prediction": pred_int,
                "diagnosis": diagnosis,
                "probabilities": {
                    "Malignant": round(p_malignant, 6),
                    "Benign": round(p_benign, 6),
                },
                "model_source": loaded_model.source,
                "model_version": loaded_model.version,
            }
        )

    return results
