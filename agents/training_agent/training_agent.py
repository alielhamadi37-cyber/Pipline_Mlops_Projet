
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from config import Settings, get_settings

mlflow = None


class TrainingAgent:

    def __init__(self, settings: Settings | None = None):

        cfg = settings or get_settings()

        # ==========================================
        # 1. CONFIGURATION DES CHEMINS
        # ==========================================

        self.dataset_path = Path(cfg.cleaned_data_path)

        self.models_dir = Path(cfg.models_dir)
        self.reports_dir = Path(cfg.reports_dir)

        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        self.model_path = Path(cfg.model_local_path)
        self.model_path.parent.mkdir(parents=True, exist_ok=True)

        self.report_path = (
            self.reports_dir / "classification_report.txt"
        )

        self.confusion_matrix_path = (
            self.reports_dir / "confusion_matrix.txt"
        )

        # ==========================================
        # 2. INITIALISATION DES DONNEES
        # ==========================================

        self.df = None

        self.X = None
        self.y = None

        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

        self.model = None
        self.y_pred = None

        self.metrics = {}

        # ==========================================
        # 3. PARAMETRES DU MODELE
        # ==========================================

        self.test_size = cfg.test_size
        self.random_state = cfg.random_state

        self.params = {
            "n_estimators": cfg.n_estimators,
            "max_depth": cfg.max_depth,
            "random_state": cfg.random_state
        }

        # ==========================================
        # 4. CONFIGURATION MLFLOW
        # ==========================================

        self.mlflow_tracking_uri = cfg.mlflow_tracking_uri
        self.mlflow_experiment_name = cfg.mlflow_experiment_name
        self.registered_model_name = cfg.mlflow_model_name
        self.model_alias = cfg.mlflow_model_alias

    # ==========================================
    # 1. CHARGEMENT DU DATASET
    # ==========================================

    def load_dataset(self):

        print("\n========== DATASET LOADING ==========")

        if not self.dataset_path.is_file():

            print(
                "Dataset introuvable :",
                self.dataset_path
            )

            return False

        self.df = pd.read_csv(
            self.dataset_path
        )

        print("Dataset chargé avec succès !")
        print("Dimensions :", self.df.shape)

        return True

    # ==========================================
    # 2. PREPARATION DES DONNEES
    # ==========================================

    def prepare_data(self):

        if self.df is None:

            print(
                "Veuillez charger le dataset d'abord."
            )

            return False

        print("\n========== DATA PREPARATION ==========")

        required_columns = [
            "target",
            "diagnosis"
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in self.df.columns
        ]

        if missing_columns:

            print(
                "Colonnes manquantes :",
                missing_columns
            )

            return False

        self.X = self.df.drop(
            columns=["target", "diagnosis"]
        )

        self.y = self.df["target"]

        print("Dimensions de X :", self.X.shape)
        print("Dimensions de y :", self.y.shape)

        print("\nRépartition des classes :")
        print(self.y.value_counts())

        print("Préparation terminée !")

        return True

    # ==========================================
    # 3. DIVISION TRAIN / TEST
    # ==========================================

    def split_data(self):

        print("\n========== TRAIN / TEST SPLIT ==========")

        if self.X is None or self.y is None:

            print(
                "Veuillez préparer les données d'abord."
            )

            return False

        (
            self.X_train,
            self.X_test,
            self.y_train,
            self.y_test
        ) = train_test_split(
            self.X,
            self.y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=self.y
        )

        print("X_train :", self.X_train.shape)
        print("X_test  :", self.X_test.shape)
        print("y_train :", self.y_train.shape)
        print("y_test  :", self.y_test.shape)

        print("Division terminée !")

        return True

    # ==========================================
    # 4. ENTRAINEMENT DU MODELE
    # ==========================================

    def train_model(self):

        print("\n========== MODEL TRAINING ==========")

        if self.X_train is None or self.y_train is None:

            print(
                "Veuillez diviser les données d'abord."
            )

            return False

        self.model = RandomForestClassifier(
            **self.params
        )

        self.model.fit(
            self.X_train,
            self.y_train
        )

        print(
            "Entraînement terminé avec succès !"
        )

        print("Algorithme : Random Forest")
        print("Paramètres :", self.params)

        return True

    # ==========================================
    # 5. EVALUATION DU MODELE
    # ==========================================

    def evaluate_model(self):

        print("\n========== MODEL EVALUATION ==========")

        if self.model is None:

            print("Modèle non entraîné.")

            return False

        if self.X_test is None or self.y_test is None:

            print("Données de test indisponibles.")

            return False

        self.y_pred = self.model.predict(
            self.X_test
        )

        # Métriques globales et classe maligne (0)

        accuracy = accuracy_score(
            self.y_test,
            self.y_pred
        )

        precision = precision_score(
            self.y_test,
            self.y_pred,
            pos_label=0,
            zero_division=0
        )

        recall = recall_score(
            self.y_test,
            self.y_pred,
            pos_label=0,
            zero_division=0
        )

        f1 = f1_score(
            self.y_test,
            self.y_pred,
            pos_label=0,
            zero_division=0
        )

        self.metrics = {
            "accuracy": float(accuracy),
            "precision_malignant": float(precision),
            "recall_malignant": float(recall),
            "f1_malignant": float(f1)
        }

        print(f"Accuracy  : {accuracy:.4f}")
        print(f"Precision : {precision:.4f}")
        print(f"Recall    : {recall:.4f}")
        print(f"F1-score  : {f1:.4f}")

        # Rapport de classification

        report = classification_report(
            self.y_test,
            self.y_pred,
            labels=[0, 1],
            target_names=["Malignant", "Benign"],
            zero_division=0
        )

        print("\nClassification Report :")
        print(report)

        # Matrice de confusion

        cm = confusion_matrix(
            self.y_test,
            self.y_pred,
            labels=[0, 1]
        )

        print("\nConfusion Matrix :")
        print(cm)

        # Sauvegarde du rapport

        self.report_path.write_text(
            report,
            encoding="utf-8"
        )

        # Sauvegarde de la matrice

        cm_text = (
            "Ordre des classes : Malignant (0), Benign (1)\n\n"
            + str(cm)
        )

        self.confusion_matrix_path.write_text(
            cm_text,
            encoding="utf-8"
        )

        print("\nRapports sauvegardés !")

        return True

    # ==========================================
    # 6. SAUVEGARDE DU MODELE
    # ==========================================

    def save_model(self):

        print("\n========== MODEL SAVING ==========")

        if self.model is None:

            print(
                "Aucun modèle à sauvegarder."
            )

            return False

        joblib.dump(
            self.model,
            self.model_path
        )

        print(
            "Modèle sauvegardé :",
            self.model_path
        )

        return True

    # ==========================================
    # 7. INTEGRATION MLFLOW
    # ==========================================

    def log_to_mlflow(
        self,
        pipeline_run_id=None,
        validation_report_path=None
    ):

        print("\n========== MLFLOW TRACKING ==========")

        if self.model is None or not self.metrics:

            print(
                "Erreur : modèle ou métriques indisponibles."
            )

            return False

        if self.X_train is None or self.X_test is None:

            print(
                "Données Train/Test indisponibles."
            )

            return False

        # Vérification des fichiers nécessaires

        required_files = [
            self.report_path,
            self.confusion_matrix_path,
            self.model_path
        ]

        if validation_report_path is not None:

            validation_report_path = Path(
                validation_report_path
            )

            required_files.append(
                validation_report_path
            )

        for file_path in required_files:

            if not file_path.is_file():

                print(
                    f"Fichier introuvable : {file_path}"
                )

                return False

        try:
            global mlflow
            if mlflow is None:
                import mlflow as _mlflow
                import mlflow.sklearn  # noqa: F401
                mlflow = _mlflow

            mlflow.set_tracking_uri(self.mlflow_tracking_uri)
            mlflow.set_experiment(self.mlflow_experiment_name)

            with mlflow.start_run(
                run_name="RandomForest_BreastCancer"
            ) as run:

                # 1. Paramètres du modèle

                mlflow.log_params(
                    self.params
                )

                mlflow.log_param(
                    "algorithm",
                    "RandomForestClassifier"
                )

                mlflow.log_param(
                    "dataset",
                    self.dataset_path.name
                )

                mlflow.log_param(
                    "train_size",
                    len(self.X_train)
                )

                mlflow.log_param(
                    "test_size",
                    len(self.X_test)
                )

                mlflow.log_param(
                    "number_of_features",
                    self.X_train.shape[1]
                )

                # 2. Tags de traçabilité

                mlflow.set_tag(
                    "model_type",
                    "RandomForestClassifier"
                )

                mlflow.set_tag(
                    "dataset_name",
                    self.dataset_path.name
                )

                if pipeline_run_id:

                    mlflow.set_tag(
                        "pipeline_run_id",
                        pipeline_run_id
                    )

                # 3. Métriques

                mlflow.log_metrics(
                    self.metrics
                )

                # 4. Rapports d'évaluation

                mlflow.log_artifact(
                    str(self.report_path),
                    artifact_path="reports"
                )

                mlflow.log_artifact(
                    str(self.confusion_matrix_path),
                    artifact_path="reports"
                )

                # 5. Rapport de validation

                if validation_report_path is not None:

                    mlflow.log_artifact(
                        str(validation_report_path),
                        artifact_path="validation"
                    )

                # 6. Modèle Joblib

                mlflow.log_artifact(
                    str(self.model_path),
                    artifact_path="model"
                )

                # 7. Enregistrement dans MLflow Model Registry

                if hasattr(mlflow, "sklearn") and hasattr(mlflow.sklearn, "log_model"):
                    model_info = mlflow.sklearn.log_model(
                        sk_model=self.model,
                        name="sklearn_model",
                        registered_model_name=self.registered_model_name,
                        serialization_format="cloudpickle",
                    )
                    version = getattr(model_info, "registered_model_version", None)
                    if (
                        version is not None
                        and self.model_alias
                        and hasattr(mlflow, "MlflowClient")
                    ):
                        client = mlflow.MlflowClient(
                            tracking_uri=self.mlflow_tracking_uri
                        )
                        client.set_registered_model_alias(
                            name=self.registered_model_name,
                            alias=self.model_alias,
                            version=str(version),
                        )

                print(
                    "\nTous les éléments ont été enregistrés !"
                )

                print(
                    "Pipeline Run ID :",
                    pipeline_run_id
                )

                print(
                    "MLflow Run ID :",
                    run.info.run_id
                )

            print(
                "\nExpérience MLflow terminée avec succès !"
            )

            return True

        except Exception as error:

            print(
                "\nErreur MLflow :",
                repr(error)
            )

            return False


# ==========================================
# 8. EXECUTION PRINCIPALE
# ==========================================

if __name__ == "__main__":

    agent = TrainingAgent()

    if agent.load_dataset():

        if agent.prepare_data():

            if agent.split_data():

                if agent.train_model():

                    if agent.evaluate_model():

                        if agent.save_model():

                            agent.log_to_mlflow()
