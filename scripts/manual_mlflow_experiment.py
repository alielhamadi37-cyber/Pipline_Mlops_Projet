import joblib
import mlflow
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from config import get_settings


def main():
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment("Projet4-MLOps-Phase1")

    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        random_state=42,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42,
    )

    with mlflow.start_run(run_name="RandomForest-First-Run"):
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions)

        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("n_estimators", 100)
        mlflow.log_param("max_depth", 5)
        mlflow.log_param("random_state", 42)

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("f1_score", f1)

        report = classification_report(y_test, predictions)
        with open("classification_report.txt", "w", encoding="utf-8") as f:
            f.write(report)

        mlflow.log_artifact("classification_report.txt")
        joblib.dump(model, "random_forest.joblib")
        mlflow.log_artifact("random_forest.joblib")

        print("Modèle enregistré dans MLflow avec Joblib")
        print("Accuracy :", accuracy)
        print("F1-score :", f1)


if __name__ == "__main__":
    main()
