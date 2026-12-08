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

Avant le démarrage, configurez quatre paires S3 distinctes dans `.env` : admin SeaweedFS, Data Agent, Serving et MLflow. Générez les access keys avec `python -c "import secrets; print(secrets.token_hex(10))"` et les secrets avec `python -c "import secrets; print(secrets.token_hex(32))"`. Ne réutilisez pas une paire et ne commitez pas `.env`.

### 2. Lancer l'infrastructure Docker (SeaweedFS + MLflow + Serving + Frontend)
```bash
docker compose up -d --build
```
- SeaweedFS S3 : `http://localhost:8333`
- MLflow UI : `http://localhost:5000`
- API FastAPI : `http://localhost:8000/docs`
- Dashboard MLOps : `http://localhost:3000/app/dashboard`
- Exécutions : `http://localhost:3000/app/runs`
- Pipeline : `http://localhost:3000/app/pipeline`
- QA Reports : `http://localhost:3000/app/qa`
- Approbations : `http://localhost:3000/app/approvals`
- Audit Logs : `http://localhost:3000/app/audit`
- Registry : `http://localhost:3000/app/registry`

Le service Serving monte `reports/` depuis l'hôte pour exposer les états persistés des runs au frontend.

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
.\.venv\Scripts\python.exe -m pytest -v
```

## Phase 2 — traçabilité et gouvernance

- Les états complets des runs sont persistés dans `reports/runs/<run_id>/state.json`.
- Les événements sont conservés en JSON Lines dans `reports/runs/<run_id>/audit.jsonl`.
- Les décisions humaines sont enregistrées dans `reports/approvals.jsonl`.
- Après approbation, le ReleaseAgent vérifie le run, le Quality Gate, le rapport QA et le lien MLflow `pipeline_run_id`, puis promeut cette version sur l'alias configuré. Aucune version n'est promue avant approbation.
- Le déploiement Kubernetes reste non implémenté; cette promotion MLflow ne constitue pas un déploiement en production.
- Le rapport QA consolidé est écrit dans `reports/qa_report.json`.
- Le QA de robustesse compare les prédictions/probabilités/métriques avant et après perturbations contrôlées.
- Les seuils sont configurables avec `ROBUSTNESS_PREDICTION_AGREEMENT_MIN`, `ROBUSTNESS_PROBABILITY_MAE_MAX`, `ROBUSTNESS_METRIC_DEGRADATION_MAX` et `ROBUSTNESS_EXTREME_PREDICTION_AGREEMENT_MIN`.
- Fairness est `NOT_EVALUATED` tant qu'une variable de groupe sensible fiable n'est pas fournie. Pour une future évaluation par groupes, installer `requirements-qa.txt` et fournir les étiquettes de groupes indépendamment des caractéristiques médicales.
- `FAIRNESS_REQUIRED=true` bloque le run (`BLOCKED`) avec un Quality Gate `REVIEW` si Fairness obligatoire ne peut pas être évaluée; les seuils et effectifs minimum sont configurables dans `.env.example`.
- La configuration est fail-closed par défaut : `HUMAN_APPROVAL_REQUIRED=true` et `ALLOW_LOCAL_MODEL_FALLBACK=false`. Une version candidate reste sans alias champion jusqu'à l'approbation API via `APPROVAL_API_TOKEN`; le fallback local peut être activé explicitement pour le développement seulement. Ce jeton partagé ne remplace pas un fournisseur d'identité.
- Un échec de robustesse fait échouer le Quality Gate et bloque la sauvegarde/déploiement du candidat.
- Fairlearn est optionnel (`requirements-qa.txt`); le dataset Breast Cancer ne contient actuellement aucune variable sensible métier fiable, donc les rapports restent `NOT_EVALUATED` sans groupes externes fiables.
- Evidently n'est pas intégré sans données de référence/comparaison temporelles.
- Le journal JSON Lines garantit l'ajout et le fsync de chaque événement; il ne constitue pas une garantie cryptographique d'immutabilité ni un contrôle d'accès physique.
- SeaweedFS est utilisé comme stockage objet compatible S3, et non comme MinIO. Son acceptation doit être confirmée avec l'enseignant si ce choix impose une contrainte spécifique.
- Le serveur MLflow utilise son application Basic Auth avec permissions par workspace/ressource; `mlflow-auth-bootstrap` crée les comptes de service et leurs rôles au démarrage. Il faut configurer un mot de passe admin et un mot de passe distinct pour chaque compte dans `.env`. `MLFLOW_FLASK_SERVER_SECRET_KEY` doit aussi contenir une clé aléatoire persistante pour la protection CSRF.
- Training peut enregistrer des versions, Validation et Serving ont des droits de lecture, et Release peut promouvoir. Un contrôle serveur supplémentaire refuse les mutations d'alias hors du compte Release, y compris pour un utilisateur MLflow autrement autorisé à modifier des modèles.
- Les mots de passe MLflow doivent être distincts et contenir au moins 24 caractères; générez-en un par compte avec `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Ne copiez pas ces secrets dans Git.
- SeaweedFS charge une configuration S3 dédiée au démarrage : Data Agent a lecture/écriture/liste sur `mlops-datasets`, Serving a un accès en lecture seule à `mlflow-artifacts`, et MLflow peut lire/écrire uniquement dans ce bucket. Training et Validation passent par le proxy d'artefacts MLflow et ne reçoivent pas de credentials S3. La clé admin n'est fournie qu'au conteneur SeaweedFS. Les credentials par composant sont obligatoires, uniques, et aucun identifiant global de secours n'est accepté.
- Le port MLflow et le stockage S3 utilisent HTTP pour la démonstration locale. Ne les exposez pas à un réseau non fiable sans TLS et gestion de secrets adaptée.
