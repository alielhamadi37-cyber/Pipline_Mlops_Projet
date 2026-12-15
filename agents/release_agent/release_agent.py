import json
from pathlib import Path
from typing import Optional

from config import Settings, get_settings, mlflow_auth_context
from orchestration.human_approval import HumanApprovalStore
from orchestration.pipeline_state import PipelineState


class ReleaseAgent:
    """Promote les modèles approuvés; le déploiement Kubernetes reste simulé."""

    def __init__(self, reports_dir: Path, settings: Optional[Settings] = None):
        self.reports_dir = Path(reports_dir)
        self.settings = settings or get_settings()
        if self.settings.human_approval_required and not self.settings.approval_signing_key:
            raise RuntimeError(
                "APPROVAL_SIGNING_KEY est obligatoire pour vérifier les approbations."
            )
        self.approvals = HumanApprovalStore(
            reports_dir,
            signing_key=self.settings.approval_signing_key or "",
        )

    def _validate_candidate(self, run_id: str, model_version: Optional[str]):
        state = PipelineState.load(run_id, self.reports_dir)
        if state.status != "PENDING_APPROVAL":
            raise ValueError("Le run n'est pas en attente d'approbation.")
        if state.quality_gate_status != "ACCEPTED":
            raise ValueError("Le Quality Gate doit être accepté.")
        if not model_version or str(state.model_version) != str(model_version):
            raise ValueError("La version du modèle ne correspond pas au run.")

        qa_path = self.reports_dir / "runs" / run_id / "qa_report.json"
        if not qa_path.is_file():
            raise ValueError("Rapport QA introuvable pour ce run.")
        qa_report = json.loads(qa_path.read_text(encoding="utf-8"))
        if (
            qa_report.get("run_id") != run_id
            or qa_report.get("quality_gate", {}).get("status") != "PASS"
        ):
            raise ValueError("Le rapport QA n'autorise pas la promotion.")

        return state

    def promote_approved_model(
        self,
        run_id: str,
        model_version: Optional[str],
    ) -> dict:
        approval = self.approvals.get(run_id)
        if approval is None or approval.get("status") != "APPROVED":
            raise ValueError("Approbation humaine APPROVED requise.")

        self._validate_candidate(run_id, model_version)
        if not self.settings.mlflow_model_alias:
            raise ValueError("Alias MLflow cible non configuré.")

        import mlflow

        with mlflow_auth_context(self.settings, "release_agent"):
            client = mlflow.MlflowClient(
                tracking_uri=self.settings.mlflow_tracking_uri
            )
            registered_version = client.get_model_version(
                self.settings.mlflow_model_name,
                str(model_version),
            )
            run = client.get_run(registered_version.run_id)
            if run.data.tags.get("pipeline_run_id") != run_id:
                raise ValueError(
                    "La version MLflow n'appartient pas à l'exécution approuvée."
                )
            client.set_registered_model_alias(
                name=self.settings.mlflow_model_name,
                alias=self.settings.mlflow_model_alias,
                version=str(model_version),
            )

        return {
            "promoted": True,
            "model_name": self.settings.mlflow_model_name,
            "model_version": str(model_version),
            "alias": self.settings.mlflow_model_alias,
        }

    def deploy(
        self,
        run_id: str,
        quality_gate_status: str,
        model_version: Optional[str] = None,
    ) -> dict:
        if quality_gate_status != "ACCEPTED":
            return {"deployed": False, "reason": "Quality Gate non accepté"}

        approval = self.approvals.get(run_id)
        if approval is None or approval["status"] != "APPROVED":
            return {"deployed": False, "reason": "Approbation humaine APPROVED requise"}

        if not model_version:
            return {"deployed": False, "reason": "Version du modèle absente"}

        return {
            "deployed": True,
            "mode": "local_simulation",
            "run_id": run_id,
            "model_version": model_version,
            "health": "healthy",
            "rollback": "Conserver la version précédente; restaurer l'image/model précédent",
        }
