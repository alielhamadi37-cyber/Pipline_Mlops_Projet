
from pathlib import Path
import joblib
import pandas as pd

# Chemins des fichiers
MODEL_PATH = Path("models/random_forest.joblib")
DATA_PATH = Path("data/processed/breast_cancer_cleaned.csv")

# Charger le modèle entraîné
model = joblib.load(MODEL_PATH)

# Charger les données
df = pd.read_csv(DATA_PATH)

# Sélectionner une observation
X = df.drop(columns=["target", "diagnosis"])
sample = X.iloc[[0]]

# Effectuer la prédiction
prediction = model.predict(sample)[0]

# Interpréter le résultat
result = "Malignant" if prediction == 0 else "Benign"

print("===== MODEL PREDICTION =====")
print("Prediction :", result)
print("Actual value :", df.iloc[0]["diagnosis"])
