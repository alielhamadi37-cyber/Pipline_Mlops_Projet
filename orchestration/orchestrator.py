
from datetime import datetime
from pathlib import Path
import json
import gc
import logging
import shutil
import subprocess
import uuid

from agents.data_agent.data_agent import DataAgent
from agents.data_agent.data_quality import DataQuality
from agents.training_agent.training_agent import TrainingAgent
from agents.validation_agent.validation_agent import ValidationAgent
from config import Settings, get_settings, mlflow_auth_context
from orchestration.pipeline_state import PipelineState
from orchestration.audit_log import AuditLog


logger = logging.getLogger(__name__)


class Orchestrator:
    """
    Coordonne l'exécution complète du pipeline MLOps.

    Chaque agent conserve sa propre responsabilité.
    L'Orchestrator gère l'ordre d'exécution,
    les dépendances et les erreurs.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        raw_dataset_name: str | None = None,
        run_id: str | None = None,
    ):

        self.settings = settings or get_settings()

        # ==========================================
        # 1. CONFIGURATION DES CHEMINS
        # ==========================================

        self.raw_dataset_name = raw_dataset_name or self.settings.raw_dataset_name

        self.raw_data = Path(self.settings.raw_data_path)

        self.cleaned_data = Path(self.settings.cleaned_data_path)

        self.quality_report = Path(self.settings.quality_report_path)

        self.manifest_dir = Path(self.settings.manifest_dir)

        self.verification_path = Path(self.settings.verification_path)

        self.validation_report = Path(self.settings.validation_report_path)

        self.target_columns = [
            "target",
            "diagnosis"
        ]

        # ==========================================
        # 2. IDENTIFIANT UNIQUE DU PIPELINE
        # ==========================================

        self.run_id = run_id or (
            f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_"
            f"{uuid.uuid4().hex[:8]}"
        )

        self.dataset_hash = None
        self.storage_key = None
        self.dataset_id = None
        self.dataset_version = None
        self.state = PipelineState(run_id=self.run_id)
        self.state.dataset_id = Path(self.raw_dataset_name).name
        self.state.storage_key = self.raw_dataset_name
        self.audit = AuditLog(run_id=self.run_id, reports_dir=self.settings.reports_dir)

    def _agent_started(self, agent: str) -> None:
        self.state.set_agent_status(agent, "IN_PROGRESS")
        self.state.save(self.settings.reports_dir)

    def _agent_completed(self, agent: str) -> None:
        self.state.set_agent_status(agent, "COMPLETED")
        self.state.mark_completed(agent)
        self.state.save(self.settings.reports_dir)

    # ==========================================
    # JOURNALISATION DES ETAPES
    # ==========================================

    def _log_step(
        self,
        number,
        total,
        description
    ):

        logger.info(
            "\n[ETAPE %s/%s] %s",
            number,
            total,
            description
        )

    # ==========================================
    # 1. DATA AGENT
    # ==========================================

    def _run_data_agent(self):

        self._log_step(
            1,
            6,
            "DATA AGENT"
        )

        data_agent = DataAgent(settings=self.settings)

        if not data_agent.test_connection():

            raise RuntimeError(
                "Connexion SeaweedFS impossible."
            )

        self.raw_data.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        if not data_agent.download_file(
            self.raw_dataset_name,
            self.raw_data
        ):

            raise RuntimeError(
                "Téléchargement du dataset échoué."
            )

        logger.info(
            "Dataset brut téléchargé avec succès."
        )

        return data_agent

    # ==========================================
    # 2. DATA QUALITY
    # ==========================================

    def _run_data_quality(self):

        self._log_step(
            2,
            6,
            "DATA QUALITY"
        )

        quality_agent = DataQuality(
            file_path=str(self.raw_data),
            target_columns=self.target_columns
            + (
                [self.settings.fairness_sensitive_feature]
                if self.settings.fairness_sensitive_feature
                else []
            ),
            output_dir=self.cleaned_data.parent
        )

        quality_agent.run(
            outlier_method="none"
        )

        validation = quality_agent.report.get(
            "validation",
            {}
        )

        if not validation.get("valid", False):

            raise RuntimeError(
                "La validation de la qualité des données a échoué."
            )

        if not self.cleaned_data.is_file():

            raise FileNotFoundError(
                f"Dataset nettoyé introuvable : {self.cleaned_data}"
            )

        if not self.quality_report.is_file():

            raise FileNotFoundError(
                f"Rapport qualité introuvable : {self.quality_report}"
            )

        run_reports_dir = Path(self.settings.reports_dir) / "runs" / self.run_id
        run_reports_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.quality_report, run_reports_dir / "quality_report.json")

        logger.info(
            "Contrôle qualité terminé avec succès."
        )
        self.audit.record(
            "DataQuality",
            "dataset",
            "validate",
            "SUCCESS",
            metadata={"quality_report": str(self.quality_report)},
        )
        del quality_agent
        gc.collect()

    # ==========================================
    # 3. VERSIONING ET INTEGRITE
    # ==========================================

    def _version_and_verify_data(
        self,
        data_agent
    ):

        self._log_step(
            3,
            6,
            "VERSIONING ET INTEGRITE"
        )

        # Calcul SHA-256

        self.dataset_hash = data_agent.calculate_sha256(
            self.cleaned_data
        )

        self.dataset_id = self.cleaned_data.stem
        self.dataset_version = f"sha256:{self.dataset_hash[:12]}"

        # Clés de stockage

        cleaned_key = (
            f"sha256/{self.dataset_hash}/"
            f"breast_cancer_cleaned.csv"
        )
        self.storage_key = cleaned_key
        self.state.dataset_id = self.dataset_id
        self.state.dataset_sha256 = self.dataset_hash
        self.state.storage_key = cleaned_key
        self.state.save(self.settings.reports_dir)
        self.audit.record(
            "DataAgent",
            "dataset",
            "sha256_verify",
            "SUCCESS",
            metadata={"dataset_sha256": self.dataset_hash, "storage_key": cleaned_key},
        )

        quality_key = (
            f"runs/{self.run_id}/quality_report.json"
        )

        manifest_key = (
            f"runs/{self.run_id}/manifest.json"
        )

        # Création du manifeste

        manifest = {
            "run_id": self.run_id,
            "created_at": datetime.now().isoformat(),
            "dataset_name": self.cleaned_data.name,
            "sha256": self.dataset_hash,
            "storage_key": cleaned_key,
            "quality_report": quality_key,
            "versioning_method": "SHA-256"
        }

        self.manifest_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        manifest_path = (
            self.manifest_dir / "manifest.json"
        )

        with manifest_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                manifest,
                file,
                indent=4,
                ensure_ascii=False
            )

        run_reports_dir = Path(self.settings.reports_dir) / "runs" / self.run_id
        run_reports_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(manifest_path, run_reports_dir / "manifest.json")

        logger.info(
            "Empreinte SHA-256 : %s",
            self.dataset_hash
        )

        # Upload du dataset

        if not data_agent.upload_file(
            self.cleaned_data,
            cleaned_key
        ):

            raise RuntimeError(
                "Upload du dataset nettoyé échoué."
            )

        # Vérification de l'intégrité

        self.verification_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        if not data_agent.download_and_verify_file(
            cleaned_key,
            self.verification_path
        ):

            raise RuntimeError(
                "Échec de la vérification d'intégrité."
            )

        # Upload du rapport qualité

        if not data_agent.upload_file(
            self.quality_report,
            quality_key
        ):

            raise RuntimeError(
                "Upload du rapport qualité échoué."
            )

        # Upload du manifeste

        if not data_agent.upload_file(
            manifest_path,
            manifest_key
        ):

            raise RuntimeError(
                "Upload du manifeste échoué."
            )

        logger.info(
            "Dataset vérifié et versionné avec succès."
        )
        self.audit.record(
            "DataAgent",
            "dataset",
            "version_and_upload",
            "SUCCESS",
            metadata={"dataset_sha256": self.dataset_hash, "storage_key": cleaned_key},
        )

        logger.info(
            "Clé dataset : %s",
            cleaned_key
        )

        logger.info(
            "Clé rapport : %s",
            quality_key
        )

        logger.info(
            "Clé manifeste : %s",
            manifest_key
        )

    # ==========================================
    # 4. TRAINING AGENT
    # ==========================================

    def _run_training(self):

        self._log_step(
            4,
            6,
            "TRAINING AGENT"
        )

        training_agent = TrainingAgent(settings=self.settings)

        steps = [
            (
                "chargement du dataset",
                training_agent.load_dataset
            ),
            (
                "préparation des données",
                training_agent.prepare_data
            ),
            (
                "séparation Train/Test",
                training_agent.split_data
            ),
            (
                "entraînement",
                training_agent.train_model
            ),
            (
                "évaluation",
                training_agent.evaluate_model
            )
        ]

        for description, operation in steps:

            if not operation():

                raise RuntimeError(
                    f"Échec de l'étape : {description}."
                )

        logger.info(
            "Métriques du modèle :"
        )

        for name, value in training_agent.metrics.items():

            logger.info(
                "%s : %.4f",
                name,
                value
            )

        return training_agent

    # ==========================================
    # 5. VALIDATION AGENT
    # ==========================================

    def _run_validation(
        self,
        training_agent
    ):

        self._log_step(
            5,
            6,
            "VALIDATION AGENT"
        )

        validation_agent = ValidationAgent(settings=self.settings)

        robustness_result = validation_agent.robustness_check(
            dataset=training_agent.df,
            model=training_agent.model,
            X_validation=training_agent.X_test,
            y_validation=training_agent.y_test,
        )
        fairness_result = validation_agent.fairness_check(
            y_true=training_agent.y_test,
            y_pred=training_agent.y_pred,
            sensitive_features=training_agent.sensitive_features_test,
            sensitive_feature_name=self.settings.fairness_sensitive_feature,
        )
        drift_result = validation_agent.drift_check(training_agent.X)
        accepted = validation_agent.validate(
            training_agent.metrics,
            run_id=self.run_id,
            dataset_sha256=self.dataset_hash,
            robustness_result=robustness_result,
        )
        champion_metrics = self._get_champion_metrics()
        qa_report = validation_agent.build_qa_report(
            training_agent.metrics,
            champion_metrics=champion_metrics,
            dataset=training_agent.df,
            run_id=self.run_id,
            robustness_result=robustness_result,
            fairness_result=fairness_result,
            drift_result=drift_result,
        )

        validation_agent.save_report()

        results = validation_agent.validation_result

        for name, result in results["metrics"].items():

            status = (
                "PASS"
                if result["passed"]
                else "FAIL"
            )

            logger.info(
                "%s : %.4f (seuil : %.2f) => %s",
                name,
                result["value"],
                result["threshold"],
                status
            )

        logger.info(
            "Statut de validation : %s",
            results["status"]
        )
        logger.info(
            "Statut QA / robustesse : %s",
            qa_report["status"]
        )
        logger.info(
            "Rapport QA : %s",
            qa_report["report_path"]
        )

        logger.info(
            "Rapport de validation : %s",
            self.validation_report
        )

        accepted = accepted and qa_report["status"] == "PASS"
        if not accepted:
            gate_status = qa_report["status"]
            self.state.quality_gate_status = (
                "REVIEW" if gate_status == "REVIEW" else "REJECTED"
            )
            terminal_status = "BLOCKED" if gate_status == "REVIEW" else "FAILED"
            self.state.transition(terminal_status)
            self.state.save(self.settings.reports_dir)
            self.audit.record(
                "ValidationAgent",
                "quality_gate",
                "validate",
                gate_status,
                reason=qa_report["quality_gate"]["reason"],
                metadata={
                    "robustness_status": robustness_result["status"],
                    "fairness_status": fairness_result["status"],
                    "drift_status": drift_result["status"],
                    "qa_status": qa_report["status"],
                },
            )

            raise RuntimeError(
                f"Modèle bloqué : statut du Quality Gate {gate_status}."
            )

        logger.info(
            "Modèle accepté par le Validation Agent."
        )
        self.state.quality_gate_status = "ACCEPTED"
        self.state.transition("VALIDATING")
        self.state.save(self.settings.reports_dir)
        self.audit.record(
            "ValidationAgent",
            "quality_gate",
            "validate",
            "ACCEPTED",
            metadata={"robustness_status": robustness_result["status"], "qa_status": qa_report["status"]},
        )

    def _get_champion_metrics(self):
        try:
            import mlflow

            with mlflow_auth_context(self.settings, "validation_agent"):
                client = mlflow.MlflowClient(
                    tracking_uri=self.settings.mlflow_tracking_uri
                )
                champion = client.get_model_version_by_alias(
                    self.settings.mlflow_model_name,
                    self.settings.mlflow_model_alias,
                )
                run = client.get_run(champion.run_id)
                expected_metrics = {
                    "accuracy",
                    "precision_malignant",
                    "recall_malignant",
                    "f1_malignant",
                }
                metrics = {
                    key: float(value)
                    for key, value in run.data.metrics.items()
                    if key in expected_metrics
                }
                return metrics or None
        except Exception as exc:
            logger.info("Comparaison champion non disponible: %s", exc)
            return None

    # ==========================================
    # SAUVEGARDE DU MODELE
    # ==========================================

    def _save_model(
        self,
        training_agent
    ):

        if not training_agent.save_model():

            raise RuntimeError(
                "Sauvegarde du modèle échouée."
            )

        logger.info(
            "Modèle sauvegardé avec succès."
        )

    def _get_git_commit(self):
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if result.returncode == 0:
                commit = result.stdout.strip()
                return commit or None
        except Exception as exc:
            logger.warning("Commit Git indisponible pour ce run : %s", exc)
        return None

    # ==========================================
    # 6. MLFLOW TRACKING
    # ==========================================

    def _run_mlflow(
        self,
        training_agent
    ):

        self._log_step(
            6,
            6,
            "MLFLOW TRACKING"
        )

        manifest_path = self.manifest_dir / "manifest.json"
        git_commit = self._get_git_commit()

        if not training_agent.log_to_mlflow(
            pipeline_run_id=self.run_id,
            validation_report_path=self.validation_report,
            dataset_sha256=self.dataset_hash,
            storage_key=self.storage_key,
            dataset_id=self.dataset_id,
            dataset_version=self.dataset_version,
            git_commit=git_commit,
            author=self.settings.pipeline_author,
            quality_report_path=self.quality_report,
            manifest_path=manifest_path,
            validation_accepted=not self.settings.human_approval_required,
        ):

            raise RuntimeError(
                "Enregistrement des résultats dans MLflow échoué."
            )

        logger.info(
            "Résultats, modèle et rapport de validation enregistrés dans MLflow."
        )
        self.audit.record(
            "TrainingAgent",
            "mlflow",
            "register_model",
            "SUCCESS",
            metadata={
                "mlflow_run_id": training_agent.mlflow_run_id,
                "model_version": training_agent.registered_model_version,
                "alias_assigned": not self.settings.human_approval_required,
            },
        )

    # ==========================================
    # EXECUTION COMPLETE DU PIPELINE
    # ==========================================

    def run(self):

        logger.info("=" * 60)

        logger.info(
            "MLOPS PIPELINE - START"
        )

        logger.info(
            "Pipeline Run ID : %s",
            self.run_id
        )

        logger.info("=" * 60)

        try:
            if (
                self.settings.human_approval_required
                and (
                    not self.settings.approval_api_token
                    or not self.settings.approval_signing_key
                )
            ):
                raise RuntimeError(
                    "HUMAN_APPROVAL_REQUIRED est activé mais APPROVAL_API_TOKEN "
                    "ou APPROVAL_SIGNING_KEY n'est pas configuré."
                )
            self.state.transition("RUNNING")
            self.state.save(self.settings.reports_dir)
            self.audit.record("Orchestrator", "pipeline", "start", "STARTED")

            # ETAPE 1 : DATA AGENT

            self._agent_started("DataAgent")
            data_agent = self._run_data_agent()

            # ETAPE 2 : DATA QUALITY

            self._agent_started("DataQuality")
            self._run_data_quality()
            self._agent_completed("DataQuality")

            # ETAPE 3 : VERSIONING ET INTEGRITE

            self._version_and_verify_data(
                data_agent
            )
            self._agent_completed("DataAgent")

            # ETAPE 4 : TRAINING AGENT

            self._agent_started("TrainingAgent")
            training_agent = self._run_training()
            self._agent_completed("TrainingAgent")
            self.state.metrics = training_agent.metrics
            self.state.save(self.settings.reports_dir)
            self.audit.record(
                "TrainingAgent",
                "training",
                "train_and_evaluate",
                "SUCCESS",
                metadata={"metrics": training_agent.metrics},
            )

            # ETAPE 5 : VALIDATION AGENT

            self._agent_started("ValidationAgent")
            self._run_validation(
                training_agent
            )
            self._agent_completed("ValidationAgent")

            # SAUVEGARDE APRES VALIDATION

            self._save_model(
                training_agent
            )

            # ETAPE 6 : MLFLOW

            self._agent_started("MLflowAgent")
            self._run_mlflow(
                training_agent
            )
            self._agent_completed("MLflowAgent")
            self.state.model_version = training_agent.registered_model_version
            self.state.quality_gate_status = "ACCEPTED"
            if self.settings.human_approval_required:
                self.state.approval_status = "WAITING_APPROVAL"
                self.state.agent_statuses["HumanApproval"] = "WAITING_APPROVAL"
                self.state.agent_statuses["ReleaseAgent"] = "BLOCKED_BY_APPROVAL"
                self.state.transition("PENDING_APPROVAL")
                self.state.save(self.settings.reports_dir)
                self.audit.record(
                    "Orchestrator",
                    "approval",
                    "request",
                    "WAITING_APPROVAL",
                    metadata={"model_version": training_agent.registered_model_version},
                )
                logger.info(
                    "Run en attente d'approbation humaine : %s",
                    self.run_id,
                )
                return True

            self.state.transition("COMPLETED")
            self.state.agent_statuses["HumanApproval"] = "NOT_REQUIRED"
            self.state.agent_statuses["ReleaseAgent"] = "NOT_STARTED"
            self.state.save(self.settings.reports_dir)
            self.audit.record(
                "Orchestrator",
                "pipeline",
                "complete",
                "SUCCESS",
                metadata={"model_version": training_agent.registered_model_version},
            )

            # RESULTAT FINAL

            logger.info("=" * 60)

            logger.info(
                "MLOPS PIPELINE - SUCCESS"
            )

            logger.info(
                "Pipeline Run ID : %s",
                self.run_id
            )

            logger.info(
                "Dataset SHA-256 : %s",
                self.dataset_hash
            )

            logger.info(
                "Intégrité : VERIFIED"
            )

            logger.info(
                "Validation : ACCEPTED"
            )

            logger.info("=" * 60)

            return True

        except Exception as exc:

            logger.exception(
                "Pipeline arrêté. Run ID : %s",
                self.run_id
            )
            if self.state.status not in {"PENDING_APPROVAL", "COMPLETED"}:
                failed_agent = self.state.current_agent or "Orchestrator"
                self.state.mark_failed(failed_agent, str(exc))
                self.state.save(self.settings.reports_dir)
                self.audit.record(
                    "Orchestrator",
                    "pipeline",
                    "error",
                    "FAILED",
                    reason=str(exc),
                )

            return False
