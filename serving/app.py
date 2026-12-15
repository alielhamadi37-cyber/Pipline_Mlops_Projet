from contextlib import asynccontextmanager
import io
import hmac
import logging
import json
from pathlib import Path
import tempfile
import re
import zipfile
from typing import Optional
from urllib.request import urlopen

from fastapi import FastAPI, Header, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import Settings, get_settings, mlflow_auth_context
from orchestration.human_approval import HumanApprovalStore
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


class ApprovalRequest(BaseModel):
    approver: str = Field(min_length=1)
    decision: str
    reason: str = ""


class ReleaseStatusRequest(BaseModel):
    status: str
    detail: str = ""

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
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    def _read_json(path: Path) -> dict:
        if not path.is_file():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}

    def _get_run_state(run_id: str) -> dict:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
            raise HTTPException(status_code=404, detail="Exécution introuvable")
        path = cfg.reports_dir / "runs" / run_id / "state.json"
        state = _read_json(path)
        if not state:
            raise HTTPException(status_code=404, detail="Exécution introuvable")
        return state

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

    @application.get("/runs", tags=["Runs"])
    @application.get("/dashboard/runs", tags=["Dashboard"])
    def dashboard_runs() -> dict:
        runs_dir = cfg.reports_dir / "runs"
        runs = []
        if runs_dir.is_dir():
            for state_path in sorted(runs_dir.glob("*/state.json"), reverse=True):
                state = _read_json(state_path)
                if not state:
                    continue
                run_id = state["run_id"]
                audit_path = cfg.reports_dir / "runs" / run_id / "audit.jsonl"
                qa_path = cfg.reports_dir / "runs" / run_id / "qa_report.json"
                if not qa_path.is_file():
                    qa_path = cfg.reports_dir / "qa_report.json"
                qa = _read_json(qa_path) if qa_path.is_file() else {}
                if qa.get("run_id") != run_id:
                    qa = {}
                runs.append({
                    **state,
                    "qa_status": qa.get("status") if qa.get("run_id") == run_id else None,
                    "audit_available": audit_path.is_file(),
                })
        runs.sort(key=lambda run: run.get("updated_at", ""), reverse=True)
        return {"count": len(runs), "runs": runs}

    @application.get("/runs/{run_id}/state", tags=["Runs"])
    def run_state(run_id: str) -> dict:
        return _get_run_state(run_id)

    @application.get("/runs/{run_id}/qa", tags=["Runs"])
    def run_qa(run_id: str) -> dict:
        _get_run_state(run_id)
        run_report = _read_json(cfg.reports_dir / "runs" / run_id / "qa_report.json")
        if run_report.get("run_id") == run_id:
            return run_report
        latest_report = _read_json(cfg.reports_dir / "qa_report.json")
        if latest_report.get("run_id") == run_id:
            return latest_report
        return {
            "status": "NOT_AVAILABLE",
            "run_id": run_id,
            "reason": "Aucun rapport QA persistant n'est associé à cette exécution.",
        }

    @application.get("/runs/{run_id}/audit", tags=["Runs"])
    @application.get("/dashboard/runs/{run_id}/audit", tags=["Dashboard"])
    def run_audit(run_id: str) -> dict:
        _get_run_state(run_id)
        audit_path = cfg.reports_dir / "runs" / run_id / "audit.jsonl"
        events = []
        if audit_path.is_file():
            for line_number, line in enumerate(
                audit_path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if line:
                    try:
                        events.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        raise HTTPException(
                            status_code=500,
                            detail=f"Journal d'audit invalide à la ligne {line_number}",
                        ) from exc
        return {"run_id": run_id, "count": len(events), "events": events}

    @application.get("/approvals", tags=["Approvals"])
    def list_approvals() -> dict:
        if not cfg.approval_signing_key:
            raise HTTPException(
                status_code=503,
                detail="Journal d'approbation indisponible : clé de signature absente.",
            )
        try:
            history = HumanApprovalStore(
                cfg.reports_dir,
                signing_key=cfg.approval_signing_key,
            ).list()
        except (json.JSONDecodeError, ValueError, OSError) as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Journal d'approbation invalide : {exc}",
            ) from exc

        pending = []
        runs_dir = cfg.reports_dir / "runs"
        if runs_dir.is_dir():
            for state_path in runs_dir.glob("*/state.json"):
                state = _read_json(state_path)
                if (
                    state.get("status") == "PENDING_APPROVAL"
                    and state.get("approval_status") == "WAITING_APPROVAL"
                    and state.get("quality_gate_status") == "ACCEPTED"
                ):
                    qa = _read_json(
                        cfg.reports_dir / "runs" / state["run_id"] / "qa_report.json"
                    )
                    if qa.get("quality_gate", {}).get("status", qa.get("status")) != "PASS":
                        continue
                    pending.append({
                        "run_id": state["run_id"],
                        "status": "WAITING_APPROVAL",
                        "quality_gate_status": state.get("quality_gate_status"),
                        "model_version": state.get("model_version"),
                        "updated_at": state.get("updated_at"),
                    })
        return {"pending": pending, "history": history}

    @application.get("/registry", tags=["Registry"])
    @application.get("/dashboard/registry", tags=["Dashboard"])
    def model_registry() -> dict:
        try:
            import mlflow

            with mlflow_auth_context(cfg, "serving"):
                client = mlflow.MlflowClient(tracking_uri=cfg.mlflow_tracking_uri)
                versions = client.search_model_versions(
                    f"name='{cfg.mlflow_model_name}'"
                )
                alias_version = None
                try:
                    alias_version = str(
                        client.get_model_version_by_alias(
                            cfg.mlflow_model_name, cfg.mlflow_model_alias
                        ).version
                    )
                except Exception:
                    logger.info("Aucun alias champion disponible dans le Registry.")
                entries = []
                for version in versions:
                    run = client.get_run(version.run_id)
                    entries.append({
                        "name": version.name,
                        "version": str(version.version),
                        "run_id": version.run_id,
                        "created_at": getattr(version, "creation_timestamp", None),
                        "aliases": list(getattr(version, "aliases", []) or []),
                        "champion": str(version.version) == alias_version,
                        "metrics": dict(run.data.metrics),
                        "tags": dict(run.data.tags),
                    })
            entries.sort(key=lambda item: int(item["version"]), reverse=True)
            return {
                "model_name": cfg.mlflow_model_name,
                "champion_version": alias_version,
                "versions": entries,
            }
        except Exception as exc:
            logger.exception("Impossible de lire le Model Registry MLflow.")
            raise HTTPException(
                status_code=503,
                detail=f"Model Registry indisponible : {exc}",
            ) from exc

    @application.get("/dashboard/services", tags=["Dashboard"])
    def dashboard_services() -> dict:
        services = {
            "serving": {"status": "healthy"},
            "mlflow": {"status": "unavailable"},
            "object_storage": {"status": "unavailable"},
        }
        try:
            with urlopen(f"{cfg.mlflow_tracking_uri.rstrip('/')}/health", timeout=3):
                services["mlflow"] = {"status": "healthy"}
        except Exception as exc:
            logger.warning("Vérification MLflow échouée: %s", exc)
            services["mlflow"] = {"status": "unavailable", "reason": str(exc)}
        try:
            import boto3

            s3_key, s3_secret = cfg.resolve_s3_credentials("serving")
            client = boto3.client(
                "s3",
                endpoint_url=cfg.s3_endpoint_url,
                aws_access_key_id=s3_key,
                aws_secret_access_key=s3_secret,
                region_name=cfg.aws_default_region,
            )
            client.head_bucket(Bucket=cfg.mlflow_artifacts_bucket)
            services["object_storage"] = {"status": "healthy"}
        except Exception as exc:
            logger.warning("Vérification du stockage objet échouée: %s", exc)
            services["object_storage"] = {"status": "unavailable", "reason": str(exc)}
        return {"services": services}

    @application.get("/runs/{run_id}", tags=["Runs"])
    @application.get("/dashboard/runs/{run_id}", tags=["Dashboard"])
    def dashboard_run_detail(run_id: str) -> dict:
        state = _get_run_state(run_id)
        qa = run_qa(run_id)
        run_reports_dir = cfg.reports_dir / "runs" / run_id
        validation = _read_json(run_reports_dir / "validation_report.json")
        quality = _read_json(run_reports_dir / "quality_report.json")
        manifest = _read_json(run_reports_dir / "manifest.json")

        audit = run_audit(run_id)["events"]

        approval = None
        if cfg.approval_signing_key:
            approval = HumanApprovalStore(
                cfg.reports_dir,
                signing_key=cfg.approval_signing_key,
            ).get(run_id)

        return {
            "state": state,
            "qa": qa,
            "validation": validation,
            "quality": quality,
            "manifest": manifest,
            "audit": audit,
            "approval": approval,
        }


    @application.post("/internal/pipeline-runs/{run_id}/sync", tags=["Pipeline"])
    async def sync_pipeline_run(
        run_id: str,
        request: Request,
        authorization: Optional[str] = Header(default=None),
    ) -> dict:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,63}", run_id):
            raise HTTPException(status_code=404, detail="Execution not found")
        if not cfg.pipeline_report_sync_token:
            raise HTTPException(
                status_code=503,
                detail="Pipeline report sync is not configured.",
            )
        expected = f"Bearer {cfg.pipeline_report_sync_token}"
        if not authorization or not hmac.compare_digest(authorization, expected):
            raise HTTPException(status_code=403, detail="Invalid pipeline sync token")

        max_bytes = 10 * 1024 * 1024
        payload_buffer = bytearray()
        async for chunk in request.stream():
            if len(payload_buffer) + len(chunk) > max_bytes:
                raise HTTPException(status_code=413, detail="Invalid archive size")
            payload_buffer.extend(chunk)
        payload = bytes(payload_buffer)
        if not payload:
            raise HTTPException(status_code=413, detail="Invalid archive size")

        allowed_files = {
            "state.json",
            "qa_report.json",
            "validation_report.json",
            "quality_report.json",
            "manifest.json",
            "audit.jsonl",
        }
        try:
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                entries = archive.infolist()
                names = [entry.filename for entry in entries]
                if (
                    not entries
                    or len(entries) > len(allowed_files)
                    or len(names) != len(set(names))
                    or any(name not in allowed_files for name in names)
                    or sum(entry.file_size for entry in entries) > max_bytes
                ):
                    raise HTTPException(
                        status_code=400,
                        detail="Archive contains invalid run files.",
                    )
                files = {entry.filename: archive.read(entry) for entry in entries}
        except (zipfile.BadZipFile, RuntimeError, OSError) as exc:
            raise HTTPException(status_code=400, detail="Invalid ZIP archive.") from exc

        if not {"state.json", "qa_report.json"}.issubset(files):
            raise HTTPException(status_code=400, detail="Required run files are missing.")
        try:
            state = json.loads(files["state.json"])
            qa_report = json.loads(files["qa_report.json"])
            if "manifest.json" in files:
                manifest = json.loads(files["manifest.json"])
            else:
                manifest = {}
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON in run archive.") from exc

        if not isinstance(state, dict) or not isinstance(qa_report, dict) or not isinstance(manifest, dict):
            raise HTTPException(
                status_code=422,
                detail="Run reports must contain JSON objects.",
            )
        quality_gate = qa_report.get("quality_gate") or {}
        if not isinstance(quality_gate, dict):
            raise HTTPException(status_code=422, detail="Invalid QA quality gate.")
        qa_status = quality_gate.get("status", qa_report.get("status"))
        if (
            state.get("run_id") != run_id
            or state.get("status") != "PENDING_APPROVAL"
            or state.get("approval_status") != "WAITING_APPROVAL"
            or state.get("quality_gate_status") != "ACCEPTED"
            or not state.get("model_version")
            or qa_report.get("run_id") != run_id
            or qa_status != "PASS"
            or (manifest and manifest.get("run_id") != run_id)
        ):
            raise HTTPException(
                status_code=422,
                detail="Run state or QA report does not meet approval requirements.",
            )

        reports_root = Path(cfg.reports_dir)
        runs_root = reports_root / "runs"
        runs_root.mkdir(parents=True, exist_ok=True)
        run_dir = runs_root / run_id
        if run_dir.exists():
            existing_state = _read_json(run_dir / "state.json")
            if not isinstance(existing_state, dict):
                existing_state = {}
            if (
                existing_state.get("run_id") == run_id
                and existing_state.get("status") == "PENDING_APPROVAL"
                and str(existing_state.get("model_version")) == str(state["model_version"])
                and existing_state.get("dataset_sha256") == state.get("dataset_sha256")
            ):
                return {"synced": True, "already_present": True, "run_id": run_id}
            raise HTTPException(status_code=409, detail="Run directory already exists.")

        with tempfile.TemporaryDirectory(prefix=f".{run_id}.sync-", dir=runs_root) as staging_name:
            staging = Path(staging_name)
            for filename, content in files.items():
                (staging / filename).write_bytes(content)
            staging.replace(run_dir)

        from orchestration.audit_log import AuditLog

        AuditLog(run_id, reports_root).record(
            "PipelineSync",
            "run",
            "sync_reports",
            "SUCCESS",
            metadata={"source": "github_actions"},
        )
        return {"synced": True, "already_present": False, "run_id": run_id}

    @application.post("/dashboard/runs/{run_id}/approval", tags=["Dashboard"])
    def decide_run_approval(
        run_id: str,
        payload: ApprovalRequest,
        authorization: Optional[str] = Header(default=None),
    ) -> dict:
        from agents.release_agent import ReleaseAgent
        from orchestration.audit_log import AuditLog
        from orchestration.pipeline_state import PipelineState

        state = _get_run_state(run_id)
        if not cfg.approval_api_token:
            raise HTTPException(
                status_code=503,
                detail="Approbation désactivée : configurez APPROVAL_API_TOKEN côté serveur.",
            )
        if not cfg.approval_signing_key:
            raise HTTPException(
                status_code=503,
                detail="Approbation désactivée : configurez APPROVAL_SIGNING_KEY côté serveur.",
            )
        expected_authorization = f"Bearer {cfg.approval_api_token}"
        if not authorization or not hmac.compare_digest(
            authorization, expected_authorization
        ):
            raise HTTPException(status_code=403, detail="Jeton d'approbation invalide")
        if not payload.approver.strip():
            raise HTTPException(status_code=422, detail="L'approbateur est obligatoire")

        decision = payload.decision.upper()
        if decision not in {"APPROVED", "REJECTED"}:
            raise HTTPException(status_code=422, detail="Décision invalide")
        if state.get("status") != "PENDING_APPROVAL":
            raise HTTPException(
                status_code=409,
                detail="Cette exécution n'est pas en attente d'approbation.",
            )
        if state.get("quality_gate_status") != "ACCEPTED":
            raise HTTPException(
                status_code=409,
                detail="Le Quality Gate doit être accepté avant approbation.",
            )
        qa = run_qa(run_id)
        if qa.get("quality_gate", {}).get("status", qa.get("status")) != "PASS":
            raise HTTPException(
                status_code=409,
                detail="Le rapport QA n'autorise pas cette approbation.",
            )

        release_agent = None
        if decision == "APPROVED":
            release_agent = ReleaseAgent(cfg.reports_dir, settings=cfg)
            try:
                release_agent.require_deployment_configuration()
            except Exception as exc:
                raise HTTPException(
                    status_code=503,
                    detail=f"Release Kubernetes non configurée : {exc}",
                ) from exc

        record = HumanApprovalStore(
            cfg.reports_dir,
            signing_key=cfg.approval_signing_key,
        ).decide(
            run_id=run_id,
            approver=payload.approver,
            decision=decision,
            reason=payload.reason,
        )
        deployment = None
        if decision == "APPROVED":
            if release_agent is None:
                raise RuntimeError("Release Agent non initialisé après approbation.")
            try:
                deployment = release_agent.dispatch_approved_deployment(
                    run_id=run_id,
                    model_version=state.get("model_version"),
                )
            except Exception as exc:
                logger.exception(
                    "Approbation enregistrée, mais release Kubernetes échouée pour %s.",
                    run_id,
                )
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "Approbation enregistrée, mais le déclenchement du déploiement "
                        "Kubernetes a échoué : "
                        f"{exc}"
                    ),
                ) from exc
        pipeline_state = PipelineState.from_dict(state)
        pipeline_state.approval_status = decision
        pipeline_state.agent_statuses["HumanApproval"] = decision
        pipeline_state.agent_statuses["ReleaseAgent"] = (
            "DISPATCHED" if decision == "APPROVED" else "CANCELLED"
        )
        pipeline_state.transition(decision)
        pipeline_state.save(cfg.reports_dir)
        AuditLog(run_id, cfg.reports_dir).record(
            "HumanApproval",
            "approval",
            decision.lower(),
            decision,
            reason=payload.reason,
            metadata={
                "approver": payload.approver,
                "deployment": deployment,
            },
        )
        return {
            "approval": record,
            "deployment": deployment,
            "state": pipeline_state.to_dict(),
        }

    @application.post("/internal/pipeline-runs/{run_id}/release-status", tags=["Pipeline"])
    def update_release_status(
        run_id: str,
        payload: ReleaseStatusRequest,
        authorization: Optional[str] = Header(default=None),
    ) -> dict:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,63}", run_id):
            raise HTTPException(status_code=404, detail="Execution not found")
        if not cfg.pipeline_report_sync_token:
            raise HTTPException(status_code=503, detail="Release status callback is not configured.")
        expected = f"Bearer {cfg.pipeline_report_sync_token}"
        if not authorization or not hmac.compare_digest(authorization, expected):
            raise HTTPException(status_code=403, detail="Invalid release status token")

        release_status = payload.status.upper()
        if release_status not in {"COMPLETED", "FAILED"}:
            raise HTTPException(status_code=422, detail="Release status must be COMPLETED or FAILED.")
        state_payload = _get_run_state(run_id)
        if (
            state_payload.get("status") != "APPROVED"
            or state_payload.get("agent_statuses", {}).get("ReleaseAgent") != "DISPATCHED"
        ):
            raise HTTPException(status_code=409, detail="No dispatched release is awaiting completion.")

        from orchestration.audit_log import AuditLog
        from orchestration.pipeline_state import PipelineState

        pipeline_state = PipelineState.from_dict(state_payload)
        if release_status == "COMPLETED":
            pipeline_state.agent_statuses["ReleaseAgent"] = "COMPLETED"
            pipeline_state.transition("COMPLETED")
        else:
            pipeline_state.mark_failed("ReleaseAgent", payload.detail or "Kubernetes release failed.")
        pipeline_state.save(cfg.reports_dir)
        AuditLog(run_id, cfg.reports_dir).record(
            "ReleaseAgent",
            "release",
            "deploy",
            release_status,
            reason=payload.detail,
        )
        return {"run_id": run_id, "status": pipeline_state.status, "release_status": release_status}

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
