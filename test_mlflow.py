
import mlflow
import mlflow.sklearn

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

import pandas as pd
import joblib

# 1. Connexion au serveur MLflow
mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("Projet4-MLOps-Phase1")

# 2. Génération d'un dataset synthétique
X, y = make_classification(
    n_samples=1000,
    n_features=10,
    n_informative=6,
    n_redundant=2,
    random_state=42
)

# 3. Séparation des données
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# 4. Définition du modèle
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)

# 5. Entraînement et suivi MLflow
with mlflow.start_run(run_name="RandomForest-First-Run"):

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    # Enregistrement des paramètres
    mlflow.log_param("model_type", "RandomForestClassifier")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("max_depth", 5)
    mlflow.log_param("random_state", 42)

    # Enregistrement des métriques
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("f1_score", f1)

    # Enregistrement du rapport de classification
    report = classification_report(y_test, predictions)
    with open("classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    mlflow.log_artifact("classification_report.txt")

    # Enregistrement du modèle
# Sauvegarder le modèle avec Joblib
    joblib.dump(model, "random_forest.joblib")

# Enregistrer le fichier dans MLflow
    mlflow.log_artifact("random_forest.joblib")

    print("✅ Modèle enregistré dans MLflow avec Joblib")

    print("Entraînement terminé !")
    print("Accuracy :", accuracy)
    print("F1-score :", f1)
    print("Modèle enregistré dans MLflow.")
