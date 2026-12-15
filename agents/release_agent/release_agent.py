import json
import re
from pathlib import Path
from typing import Optional
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from config import Settings, get_settings, mlflow_auth_context
from orchestration.human_approval import HumanApprovalStore
from orchestration.pipeline_state import PipelineState


class ReleaseAgent:
    """Valide les modèles approuvés et déclenche leur release Kubernetes."""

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

    def _validate_mlflow_version(self, run_id: str, model_version: str) -> None:
        import mlflow

        with mlflow_auth_context(self.settings, "serving"):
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

    def require_deployment_configuration(self) -> None:
        required = {
            "GITHUB_RELEASE_TOKEN": self.settings.github_release_token,
            "GITHUB_RELEASE_REPOSITORY": self.settings.github_release_repository,
            "GITHUB_RELEASE_REF": self.settings.github_release_ref,
            "GITHUB_RELEASE_WORKFLOW": self.settings.github_release_workflow,
        }
        missing = [name for name, value in required.items() if not value]
        if missing:
            raise RuntimeError(
                "Release Kubernetes non configurée : renseignez "
                + ", ".join(missing)
                + "."
            )
        repository = self.settings.github_release_repository or ""
        if (
            not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository)
            or repository.upper() == "OWNER/REPOSITORY"
        ):
            raise ValueError("GITHUB_RELEASE_REPOSITORY doit être au format owner/repo.")
        if not re.fullmatch(
            r"[A-Za-z0-9._/-]{1,128}", self.settings.github_release_ref
        ) or ".." in self.settings.github_release_ref:
            raise ValueError("GITHUB_RELEASE_REF contient des caractères interdits.")
        if not re.fullmatch(
            r"[A-Za-z0-9._/-]{1,128}", self.settings.github_release_workflow
        ) or ".." in self.settings.github_release_workflow:
            raise ValueError("GITHUB_RELEASE_WORKFLOW contient des caractères interdits.")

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
        self._validate_mlflow_version(run_id, str(model_version))
        with mlflow_auth_context(self.settings, "release_agent"):
            import mlflow

            client = mlflow.MlflowClient(
                tracking_uri=self.settings.mlflow_tracking_uri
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

    def dispatch_approved_deployment(
        self,
        run_id: str,
        model_version: Optional[str],
    ) -> dict:
        approval = self.approvals.get(run_id)
        if approval is None or approval.get("status") != "APPROVED":
            raise ValueError("Approbation humaine APPROVED requise.")
        self._validate_candidate(run_id, model_version)
        self.require_deployment_configuration()
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,63}", run_id):
            raise ValueError("Identifiant de run invalide pour le workflow Kubernetes.")
        if not model_version or not re.fullmatch(r"[0-9]{1,20}", str(model_version)):
            raise ValueError("Version MLflow invalide pour le workflow Kubernetes.")
        self._validate_mlflow_version(run_id, str(model_version))

        repository = self.settings.github_release_repository or ""
        workflow = quote(self.settings.github_release_workflow or "", safe="/")
        endpoint = (
            "https://api.github.com/repos/"
            f"{quote(repository, safe='/')}/actions/workflows/{workflow}/dispatches"
        )
        body = json.dumps(
            {
                "ref": self.settings.github_release_ref,
                "inputs": {
                    "run_id": run_id,
                    "model_version": str(model_version),
                },
            }
        ).encode("utf-8")
        request = Request(
            endpoint,
            data=body,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {self.settings.github_release_token}",
                "Content-Type": "application/json",
                "User-Agent": "mlops-release-agent",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=15) as response:
                if response.status != 204:
                    raise RuntimeError(
                        f"GitHub Actions a répondu HTTP {response.status} "
                        "au déclenchement du workflow."
                    )
        except HTTPError as exc:
            detail = exc.read(500).decode("utf-8", errors="replace")
            raise RuntimeError(
                f"GitHub Actions a refusé le déclenchement "
                f"(HTTP {exc.code}) : {detail}"
            ) from exc
        except URLError as exc:
            raise RuntimeError(
                f"Impossible de joindre GitHub Actions : {exc.reason}"
            ) from exc

        return {
            "dispatched": True,
            "workflow": self.settings.github_release_workflow,
            "ref": self.settings.github_release_ref,
            "run_id": run_id,
            "model_version": str(model_version),
            "status": "QUEUED",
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
        release = self.dispatch_approved_deployment(run_id, model_version)
        return {"deployed": False, **release}
