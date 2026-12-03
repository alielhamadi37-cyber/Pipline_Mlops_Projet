
import pandas as pd
import mlflow
import joblib

from pathlib import Path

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


class TrainingAgent:

    def __init__(self):

        # Chemin du dataset
        self.dataset_path = Path(
            "data/processed/breast_cancer_cleaned.csv"
        )

        # Dossiers de sauvegarde
        self.models_dir = Path("models")
        self.reports_dir = Path("reports")

        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        # Dataset
        self.df = None

        # Variables X et y
        self.X = None
        self.y = None

        # Train / Test
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

        # Modèle
        self.model = None

        # Prédictions
        self.y_pred = None

        # Métriques
        self.metrics = {}

        # Paramètres du modèle
        self.params = {
            "n_estimators": 100,
            "max_depth": 5,
            "random_state": 42
        }

        # Configuration MLflow
        mlflow.set_tracking_uri("http://127.0.0.1:5000")

        mlflow.set_experiment(
            "Breast_Cancer_Classification"
        )

    # ==========================================
    # 1. CHARGEMENT DU DATASET
    # ==========================================

    def load_dataset(self):

        print("\n========== DATASET LOADING ==========")

        if not self.dataset_path.exists():
            print("Dataset introuvable :", self.dataset_path)
            return False

        self.df = pd.read_csv(self.dataset_path)

        print("Dataset chargé avec succès !")
        print("Dimensions :", self.df.shape)

        return True

    # ==========================================
    # 2. PREPARATION DES DONNEES
    # ==========================================

    def prepare_data(self):

        if self.df is None:
            print("Veuillez charger le dataset d'abord.")
            return False

        print("\n========== DATA PREPARATION ==========")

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
            print("Veuillez préparer les données d'abord.")
            return False

        (
            self.X_train,
            self.X_test,
            self.y_train,
            self.y_test
        ) = train_test_split(
            self.X,
            self.y,
            test_size=0.2,
            random_state=42,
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

        if self.X_train is None:
            print("Veuillez diviser les données d'abord.")
            return False

        self.model = RandomForestClassifier(
            **self.params
        )

        self.model.fit(
            self.X_train,
            self.y_train
        )

        print("Entraînement terminé avec succès !")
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

        self.y_pred = self.model.predict(self.X_test)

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
            "accuracy": accuracy,
            "precision_malignant": precision,
            "recall_malignant": recall,
            "f1_malignant": f1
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

        # Sauvegarder le rapport
        report_path = self.reports_dir / "classification_report.txt"

        report_path.write_text(
            report,
            encoding="utf-8"
        )

        # Sauvegarder la matrice
        cm_path = self.reports_dir / "confusion_matrix.txt"

        cm_text = (
            "Ordre des classes : Malignant (0), Benign (1)\n\n"
            + str(cm)
        )

        cm_path.write_text(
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
            print("Aucun modèle à sauvegarder.")
            return False

        model_path = self.models_dir / "random_forest.joblib"

        joblib.dump(
            self.model,
            model_path
        )

        print("Modèle sauvegardé :", model_path)

        return True

    # ==========================================
    # 7. INTEGRATION MLFLOW
    # ==========================================

    
    def log_to_mlflow(self):

        print("\n========== MLFLOW TRACKING ==========")

        if self.model is None or not self.metrics:
            print("Erreur : modèle ou métriques indisponibles.")
            return False

        try:
            with mlflow.start_run(
                run_name="RandomForest_BreastCancer"
            ) as run:

                # 1. Enregistrer les paramètres
                mlflow.log_params(self.params)

                mlflow.log_param(
                    "dataset",
                    "breast_cancer_cleaned.csv"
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
                    "algorithm",
                    "RandomForestClassifier"
                )

                # 2. Enregistrer les métriques
                mlflow.log_metrics(self.metrics)

                # 3. Enregistrer les rapports
                report_path = self.reports_dir / "classification_report.txt"
                cm_path = self.reports_dir / "confusion_matrix.txt"

                model_path = self.models_dir / "random_forest.joblib"

                required_files = [
                    report_path,
                    cm_path,
                    model_path
                ]

                for file_path in required_files:
                    if not file_path.exists():
                        raise FileNotFoundError(
                            f"Fichier introuvable : {file_path}"
                        )

                mlflow.log_artifact(
                    str(report_path),
                    artifact_path="reports"
                )

                mlflow.log_artifact(
                    str(cm_path),
                    artifact_path="reports"
                )

                # 4. Enregistrer le modèle Joblib
                mlflow.log_artifact(
                    str(model_path),
                    artifact_path="model"
                )

                print("\nTous les éléments ont été enregistrés !")
                print("Run ID :", run.info.run_id)

            print("\nExpérience MLflow terminée avec succès !")

            return True

        except Exception as error:
            print("\nErreur MLflow :", repr(error))
            return False


        print("\n========== MLFLOW TRACKING ==========")

        if self.model is None or not self.metrics:
            print("Erreur : modèle ou métriques indisponibles.")
            return False

        try:

            with mlflow.start_run(
                run_name="RandomForest_BreastCancer"
            ):

                # Enregistrer les paramètres
                mlflow.log_params(self.params)

                # Enregistrer les métriques
                mlflow.log_metrics(self.metrics)

                # Informations sur le dataset
                mlflow.log_param(
                    "dataset",
                    "breast_cancer_cleaned.csv"
                )

                mlflow.log_param(
                    "train_size",
                    len(self.X_train)
                )

                mlflow.log_param(
                    "test_size",
                    len(self.X_test)
                )

                # Enregistrer les rapports
                mlflow.log_artifact(
                    str(self.reports_dir / "classification_report.txt"),
                    artifact_path="reports"
                )

                mlflow.log_artifact(
                    str(self.reports_dir / "confusion_matrix.txt"),
                    artifact_path="reports"
                )

                # Enregistrer le modèle au format Joblib
                model_path = self.models_dir / "random_forest.joblib"

                mlflow.log_artifact(
                    str(model_path),
                    artifact_path="model"
                )

                print("Paramètres enregistrés !")
                print("Métriques enregistrées !")
                print("Rapports enregistrés !")
                print("Modèle enregistré !")

                print("\nRun ID :", mlflow.active_run().info.run_id)

            print("\nExpérience MLflow terminée avec succès !")

            return True

        except Exception as error:

            print("Erreur MLflow :", error)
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
