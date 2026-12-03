
import mlflow

mlflow.set_tracking_uri("http://localhost:5000")

mlflow.set_experiment("Breast_Cancer_Classification")

print("Test de connexion à MLflow...")

try:
    with mlflow.start_run(run_name="test_connection"):
        mlflow.log_param("test", "connexion")
        mlflow.log_metric("accuracy_test", 0.95)

    print("SUCCESS : Run créé et données enregistrées dans MLflow.")

except Exception as error:
    print("ERROR :", error)
