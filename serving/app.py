from contextlib import asynccontextmanager
import logging
from typing import Optional

from fastapi import FastAPI, HTTPException, status

from config import Settings, get_settings
from serving.model_loader import LoadedModel, ModelRegistryLoader, predict_batch
from serving.schemas import (
    FEATURE_NAMES,
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionRequest,
    PredictionResponse,
)

logger = logging.getLogger(__name__)


def load_model_into_app(
    application: FastAPI,
    model_loader: ModelRegistryLoader,
) -> Optional[LoadedModel]:
    """Charge le modèle via le loader dans l'état de l'application."""
    application.state.loaded_model = None
    try:
        application.state.loaded_model = model_loader.load()
    except Exception as exc:
        logger.error("Échec du chargement initial du modèle : %s", exc)
    return application.state.loaded_model


def create_app(
    settings: Optional[Settings] = None,
    loader: Optional[ModelRegistryLoader] = None,
) -> FastAPI:
    cfg = settings or get_settings()
    model_loader = loader or ModelRegistryLoader(settings=cfg)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        fastapi_app.state.settings = cfg
        fastapi_app.state.loader = model_loader
        load_model_into_app(fastapi_app, model_loader)
        yield

    application = FastAPI(
        title="Projet4-MLOps - Breast Cancer Serving API",
        description="API d'inférence servie avec FastAPI et MLflow Model Registry.",
        version="1.0.0",
        lifespan=lifespan,
    )

    def _require_model() -> LoadedModel:
        loaded: Optional[LoadedModel] = getattr(
            application.state, "loaded_model", None
        )
        if loaded is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Modèle non chargé. Vérifiez MLflow Model Registry ou le modèle local.",
            )
        return loaded

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    def health() -> HealthResponse:
        loaded: Optional[LoadedModel] = getattr(
            application.state, "loaded_model", None
        )
        return HealthResponse(
            status="ok" if loaded is not None else "degraded",
            model_loaded=loaded is not None,
            model_source=loaded.source if loaded else None,
            model_name=cfg.mlflow_model_name,
            model_alias=cfg.mlflow_model_alias,
        )

    @application.get("/model/info", response_model=ModelInfoResponse, tags=["Model"])
    def model_info() -> ModelInfoResponse:
        loaded: Optional[LoadedModel] = getattr(
            application.state, "loaded_model", None
        )
        return ModelInfoResponse(
            model_loaded=loaded is not None,
            model_name=cfg.mlflow_model_name,
            model_alias=cfg.mlflow_model_alias,
            model_source=loaded.source if loaded else None,
            model_version=loaded.version if loaded else None,
            run_id=loaded.run_id if loaded else None,
            expected_features=FEATURE_NAMES,
        )

    @application.post("/model/reload", response_model=ModelInfoResponse, tags=["Model"])
    def reload_model() -> ModelInfoResponse:
        try:
            loaded = model_loader.load()
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Échec du rechargement du modèle : {exc}",
            ) from exc

        application.state.loaded_model = loaded
        return ModelInfoResponse(
            model_loaded=True,
            model_name=cfg.mlflow_model_name,
            model_alias=cfg.mlflow_model_alias,
            model_source=loaded.source,
            model_version=loaded.version,
            run_id=loaded.run_id,
            expected_features=FEATURE_NAMES,
        )

    @application.post("/predict", response_model=PredictionResponse, tags=["Inference"])
    def predict(payload: PredictionRequest) -> PredictionResponse:
        loaded = _require_model()
        result = predict_batch(loaded, [payload.features])[0]
        return PredictionResponse(**result)

    @application.post(
        "/predict/batch",
        response_model=BatchPredictionResponse,
        tags=["Inference"],
    )
    def predict_many(payload: BatchPredictionRequest) -> BatchPredictionResponse:
        loaded = _require_model()
        items = [item.features for item in payload.items]
        results = predict_batch(loaded, items)
        return BatchPredictionResponse(
            count=len(results),
            predictions=[PredictionResponse(**res) for res in results],
        )

    return application


app = create_app()
