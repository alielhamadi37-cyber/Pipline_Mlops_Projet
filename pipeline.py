
from pathlib import Path
from datetime import datetime
import json

from agents.data_agent.data_agent import DataAgent
from agents.data_agent.data_quality import DataQuality
from agents.training_agent.training_agent import TrainingAgent


# ==========================================
# CONFIGURATION
# ==========================================

RAW_DATA = "data/raw/breast_cancer_downloaded.csv"

TARGET_COLUMNS = ["target", "diagnosis"]

CLEANED_DATA = Path(
    "data/processed/breast_cancer_cleaned.csv"
)

QUALITY_REPORT = Path(
    "data/processed/quality_report.json"
)

MANIFEST_DIR = Path("data/processed")

VERIFICATION_PATH = Path(
    "data/processed/verification/breast_cancer_downloaded.csv"
)


# ==========================================
# PIPELINE PRINCIPAL
# ==========================================

def run_pipeline():

    print("\n")
    print("=" * 55)
    print("          MLOPS PIPELINE - START")
    print("=" * 55)

    try:

        # Créer un identifiant unique pour cette exécution
        run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")

        print(f"\nIdentifiant de cette exécution : {run_id}")

        # ======================================
        # ETAPE 1 : DATA AGENT
        # ======================================

        print("\n[ETAPE 1/5] DATA AGENT")

        data_agent = DataAgent()

        # Vérifier la connexion avec SeaweedFS
        if not data_agent.test_connection():
            raise RuntimeError(
                "Connexion SeaweedFS impossible."
            )

        # Télécharger le dataset brut
        if not data_agent.download_file(
            "breast_cancer.csv",
            RAW_DATA
        ):
            raise RuntimeError(
                "Téléchargement du dataset échoué."
            )

        print("Data Agent terminé avec succès !")

        # ======================================
        # ETAPE 2 : DATA QUALITY AGENT
        # ======================================

        print("\n[ETAPE 2/5] DATA QUALITY AGENT")

        quality_agent = DataQuality(
            file_path=RAW_DATA,
            target_columns=TARGET_COLUMNS
        )

        # Exécuter le nettoyage et la validation
        quality_agent.run(outlier_method="none")

        # Vérifier la validation
        validation = quality_agent.report.get(
            "validation", {}
        )

        if not validation.get("valid", False):
            raise RuntimeError(
                "La validation du dataset a échoué."
            )

        # Vérifier l'existence du dataset nettoyé
        if not CLEANED_DATA.exists():
            raise RuntimeError(
                "Le dataset nettoyé est introuvable."
            )

        # Vérifier l'existence du rapport qualité
        if not QUALITY_REPORT.exists():
            raise RuntimeError(
                "Le rapport qualité est introuvable."
            )

        print("Data Quality Agent terminé avec succès !")

        # ======================================
        # ETAPE 3 : VERSIONING SHA-256
        # ======================================

        print(
            "\n[ETAPE 3/5] VERSIONING SHA-256 ET SEAWEEDFS"
        )

        # --------------------------------------
        # 1. Calcul du hash du dataset
        # --------------------------------------

        dataset_hash = data_agent.calculate_sha256(
            CLEANED_DATA
        )

        print("\nEmpreinte SHA-256 du dataset :")
        print(dataset_hash)

        # --------------------------------------
        # 2. Création des chemins de stockage
        # --------------------------------------

        cleaned_key = (
            f"sha256/{dataset_hash}/breast_cancer_cleaned.csv"
        )

        quality_key = (
            f"runs/{run_id}/quality_report.json"
        )

        manifest_key = (
            f"runs/{run_id}/manifest.json"
        )

        # --------------------------------------
        # 3. Création du manifeste
        # --------------------------------------

        manifest = {
            "run_id": run_id,
            "created_at": datetime.now().isoformat(),
            "dataset_name": CLEANED_DATA.name,
            "sha256": dataset_hash,
            "storage_key": cleaned_key,
            "quality_report": quality_key,
            "versioning_method": "SHA-256"
        }

        MANIFEST_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        manifest_path = MANIFEST_DIR / "manifest.json"

        with open(
            manifest_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                manifest,
                file,
                indent=4,
                ensure_ascii=False
            )

        # --------------------------------------
        # 4. Upload du dataset nettoyé
        # --------------------------------------

        print("\nEnvoi du dataset nettoyé...")

        if not data_agent.upload_file(
            CLEANED_DATA,
            cleaned_key
        ):
            raise RuntimeError(
                "Upload du dataset nettoyé vers SeaweedFS échoué."
            )

        # --------------------------------------
        # 5. Vérification de l'intégrité
        # --------------------------------------

        print("\nVérification de l'intégrité du dataset...")

        if not data_agent.download_and_verify_file(
            cleaned_key,
            VERIFICATION_PATH
        ):
            raise RuntimeError(
                "La vérification d'intégrité du dataset a échoué."
            )

        print("\nIntégrité du dataset confirmée !")

        # --------------------------------------
        # 6. Upload du rapport qualité
        # --------------------------------------

        print("\nEnvoi du rapport qualité...")

        if not data_agent.upload_file(
            QUALITY_REPORT,
            quality_key
        ):
            raise RuntimeError(
                "Upload du rapport qualité vers SeaweedFS échoué."
            )

        # --------------------------------------
        # 7. Upload du manifeste
        # --------------------------------------

        print("\nEnvoi du manifeste de version...")

        if not data_agent.upload_file(
            manifest_path,
            manifest_key
        ):
            raise RuntimeError(
                "Upload du manifeste vers SeaweedFS échoué."
            )

        print("\nVersion enregistrée avec succès !")

        print(f"Run ID       : {run_id}")
        print(f"SHA-256      : {dataset_hash}")
        print(f"Dataset      : {cleaned_key}")
        print(f"Rapport      : {quality_key}")
        print(f"Manifest     : {manifest_key}")
        print("Intégrité    : VERIFIED")

        # ======================================
        # ETAPE 4 : TRAINING AGENT
        # ======================================

        print("\n[ETAPE 4/5] TRAINING AGENT")

        training_agent = TrainingAgent()

        # Charger le dataset nettoyé
        if not training_agent.load_dataset():
            raise RuntimeError(
                "Chargement du dataset échoué."
            )

        # Préparer X et y
        if not training_agent.prepare_data():
            raise RuntimeError(
                "Préparation des données échouée."
            )

        # Séparer Train et Test
        if not training_agent.split_data():
            raise RuntimeError(
                "Séparation Train/Test échouée."
            )

        # Entraîner le modèle
        if not training_agent.train_model():
            raise RuntimeError(
                "Entraînement du modèle échoué."
            )

        # Évaluer le modèle
        if not training_agent.evaluate_model():
            raise RuntimeError(
                "Évaluation du modèle échouée."
            )

        # Sauvegarder le modèle
        if not training_agent.save_model():
            raise RuntimeError(
                "Sauvegarde du modèle échouée."
            )

        print("Training Agent terminé avec succès !")

        # ======================================
        # ETAPE 5 : MLFLOW TRACKING
        # ======================================

        print("\n[ETAPE 5/5] MLFLOW TRACKING")

        # Enregistrer les paramètres, métriques et artefacts
        if not training_agent.log_to_mlflow():
            raise RuntimeError(
                "Enregistrement MLflow échoué."
            )

        print("Résultats enregistrés dans MLflow !")

        # ======================================
        # FIN DU PIPELINE
        # ======================================

        print("\n")
        print("=" * 55)
        print("       MLOPS PIPELINE TERMINÉ AVEC SUCCÈS")
        print("=" * 55)

        print(f"\nIdentifiant de l'exécution : {run_id}")
        print(f"Hash SHA-256 : {dataset_hash}")
        print("Vérification d'intégrité : SUCCESS")

        return True

    except Exception as error:

        print("\n")
        print("=" * 55)
        print("          ERREUR DANS LE PIPELINE")
        print("=" * 55)

        print("Détail :", error)
        print("\nLe pipeline a été arrêté.")

        return False


# ==========================================
# POINT D'ENTREE DU PROGRAMME
# ==========================================

if __name__ == "__main__":

    run_pipeline()
