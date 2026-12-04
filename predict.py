
import joblib
import pandas as pd

from config import get_settings

settings = get_settings()

# Chemins des fichiers
MODEL_PATH = settings.model_local_path
DATA_PATH = settings.cleaned_data_path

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
