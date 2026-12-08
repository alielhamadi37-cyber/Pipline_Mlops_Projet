import mlflow

from config import get_settings


def main():
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    print("Test de connexion à MLflow...")

    try:
        with mlflow.start_run(run_name="test_connection"):
            mlflow.log_param("test", "connexion")
            mlflow.log_metric("accuracy_test", 0.95)

        print("SUCCESS : Run créé et données enregistrées dans MLflow.")
    except Exception as error:
        print("ERROR :", error)


if __name__ == "__main__":
    main()
