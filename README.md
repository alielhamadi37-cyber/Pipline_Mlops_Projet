# Projet4-MLOps

Plateforme MLOps modulaire orientée agents pour la classification du cancer du sein (*Breast Cancer*), avec stockage S3 (**SeaweedFS**), validation des données (**Great Expectations**), suivi d'expériences & Model Registry (**MLflow**) et API d'inférence (**FastAPI**).

## Architecture

- `config.py` / `.env.example` : Configuration centralisée via variables d'environnement (`python-dotenv`).
- `agents/data_agent/` :
  - `data_agent.py` : Ingestion, upload/download S3 (SeaweedFS) et vérification d'intégrité SHA-256.
  - `data_quality.py` : Profiling, nettoyage, détection/traitement des outliers et validation Great Expectations.
- `agents/training_agent/training_agent.py` : Split stratifié, entraînement `RandomForestClassifier`, métriques, sauvegarde Joblib et enregistrement dans **MLflow Model Registry** (alias `champion`).
- `agents/validation_agent/validation_agent.py` : Validation Gate sur seuils configurables (`>= 0.90` par défaut).
- `orchestration/orchestrator.py` & `pipeline.py` : Orchestration complète en 6 étapes avec `run_id` et `manifest.json`.
- `serving/` : API FastAPI (`app.py`, `schemas.py`, `model_loader.py`) chargeant le modèle depuis MLflow Model Registry (`models:/<name>@<alias>`) avec fallback local optionnel.

## Démarrage rapide

### 1. Configuration
Copier `.env.example` vers `.env` et adapter si besoin :
```bash
cp .env.example .env
```

### 2. Lancer l'infrastructure Docker (SeaweedFS + MLflow + Serving)
```bash
docker compose up -d --build
```
- SeaweedFS S3 : `http://localhost:8333`
- MLflow UI : `http://localhost:5000`
- API FastAPI : `http://localhost:8000/docs`

### 3. Exécuter le pipeline d'entraînement
```bash
python pipeline.py
```

### 4. Lancer l'API en local (hors Docker)
```bash
uvicorn serving.app:app --host 0.0.0.0 --port 8000
```
Endpoints disponibles :
- `GET /health`
- `GET /model/info`
- `POST /model/reload`
- `POST /predict`
- `POST /predict/batch`

### 5. Exécuter les tests
```bash
pytest
```
