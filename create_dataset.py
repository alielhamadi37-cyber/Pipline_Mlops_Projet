
from pathlib import Path
import pandas as pd
from sklearn.datasets import load_breast_cancer

# 1. Charger le dataset depuis scikit-learn
dataset = load_breast_cancer(as_frame=True)

# 2. Récupérer les données
df = dataset.frame.copy()

# 3. Ajouter le nom de la classe
df["diagnosis"] = df["target"].map({
    0: "malignant",
    1: "benign"
})

# 4. Créer le dossier de destination
output_dir = Path("data/raw")
output_dir.mkdir(parents=True, exist_ok=True)

# 5. Enregistrer le dataset au format CSV
output_file = output_dir / "breast_cancer.csv"
df.to_csv(output_file, index=False)

# 6. Afficher les informations
print("Dataset créé avec succès !")
print(f"Fichier : {output_file}")
print(f"Dimensions : {df.shape}")
print("\nAperçu des données :")
print(df.head())
print("\nRépartition des classes :")
print(df["diagnosis"].value_counts())
