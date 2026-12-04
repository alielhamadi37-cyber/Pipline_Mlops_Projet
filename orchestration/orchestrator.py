
from datetime import datetime
from pathlib import Path
import json
import logging
import uuid

from agents.data_agent.data_agent import DataAgent
from agents.data_agent.data_quality import DataQuality
from agents.training_agent.training_agent import TrainingAgent
from agents.validation_agent.validation_agent import ValidationAgent
from config import Settings, get_settings


logger = logging.getLogger(__name__)


class Orchestrator:
    """
    Coordonne l'exécution complète du pipeline MLOps.

    Chaque agent conserve sa propre responsabilité.
    L'Orchestrator gère l'ordre d'exécution,
    les dépendances et les erreurs.
    """

    def __init__(self, settings: Settings | None = None):

        self.settings = settings or get_settings()

        # ==========================================
        # 1. CONFIGURATION DES CHEMINS
        # ==========================================

        self.raw_dataset_name = self.settings.raw_dataset_name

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

        self.run_id = (
            f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_"
            f"{uuid.uuid4().hex[:8]}"
        )

        self.dataset_hash = None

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
            target_columns=self.target_columns,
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

        logger.info(
            "Contrôle qualité terminé avec succès."
        )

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

        # Clés de stockage

        cleaned_key = (
            f"sha256/{self.dataset_hash}/"
            f"breast_cancer_cleaned.csv"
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

        accepted = validation_agent.validate(
            training_agent.metrics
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
            "Rapport de validation : %s",
            self.validation_report
        )

        if not accepted:

            raise RuntimeError(
                "Modèle rejeté : les seuils de validation ne sont pas atteints."
            )

        logger.info(
            "Modèle accepté par le Validation Agent."
        )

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

        if not training_agent.log_to_mlflow(
            pipeline_run_id=self.run_id,
            validation_report_path=self.validation_report
        ):

            raise RuntimeError(
                "Enregistrement des résultats dans MLflow échoué."
            )

        logger.info(
            "Résultats, modèle et rapport de validation enregistrés dans MLflow."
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

            # ETAPE 1 : DATA AGENT

            data_agent = self._run_data_agent()

            # ETAPE 2 : DATA QUALITY

            self._run_data_quality()

            # ETAPE 3 : VERSIONING ET INTEGRITE

            self._version_and_verify_data(
                data_agent
            )

            # ETAPE 4 : TRAINING AGENT

            training_agent = self._run_training()

            # ETAPE 5 : VALIDATION AGENT

            self._run_validation(
                training_agent
            )

            # SAUVEGARDE APRES VALIDATION

            self._save_model(
                training_agent
            )

            # ETAPE 6 : MLFLOW

            self._run_mlflow(
                training_agent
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

        except Exception:

            logger.exception(
                "Pipeline arrêté. Run ID : %s",
                self.run_id
            )

            return False
