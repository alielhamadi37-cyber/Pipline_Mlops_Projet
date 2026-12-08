# AUDIT_PHASE2 — Audit technique approfondi de Projet4-MLOps

Date de l'audit : 2026-12-05
Branche Git auditée : `feature/phase2` (commit `f164f992`)
Environnement Python : `.venv` — Python `3.12.10`

---

## 1. Architecture réellement découverte

Le projet suit une architecture modulaire orientée agents coordonnée par un orchestrateur central, appuyée par une infrastructure Docker Compose :

- **Configuration** : `config.py` (`Settings`, `get_settings()`) + `.env.example` (`python-dotenv`).
- **Agents métier (`agents/`)** :
  - `agents/data_agent/data_agent.py` (`DataAgent`) : client S3 `boto3` connecté à SeaweedFS (`http://localhost:8333`, bucket `mlops-datasets`), calcul SHA-256 et vérification d'intégrité (`hmac.compare_digest`).
  - `agents/data_agent/data_quality.py` (`DataQuality`) : profiling, nettoyage (infinis, texte, colonnes vides/constantes, doublons, imputation médiane/mode, détection/capping IQR) et validation Great Expectations (`1.25.0`).
  - `agents/training_agent/training_agent.py` (`TrainingAgent`) : split stratifié 80/20, `RandomForestClassifier`, métriques globales et classe `Malignant` (`pos_label=0`), export rapports/Joblib et suivi MLflow + Model Registry (`BreastCancerRandomForest`, alias `champion`).
  - `agents/validation_agent/validation_agent.py` (`ValidationAgent`) : Quality Gate automatique sur 4 métriques (`>= 0.90` par défaut) et export `reports/validation_report.json`.
- **Orchestration** : `orchestration/orchestrator.py` (`Orchestrator`) + point d'entrée `pipeline.py` (6 étapes séquentielles).
- **Serving** : `serving/app.py`, `serving/schemas.py`, `serving/model_loader.py` (API FastAPI avec chargement MLflow Model Registry et fallback local `models/random_forest.joblib`).
- **Infrastructure Docker** : `docker-compose.yml` (`seaweedfs`, `mlflow`, `serving`), `Dockerfile.serving`, `requirements-serving.txt`.
- **Tests & scripts** : `pytest.ini`, `tests/` (6 fichiers, 38 tests), `scripts/` (3 scripts manuels isolés).

---

## 2. Synthèse globale (Tableau d'audit)

| Fonctionnalité | Fichiers concernés | État | Preuve du test | Travail restant |
|---|---|---|---|---|
| **A. Métadonnées MLflow** | `agents/training_agent/training_agent.py`, `orchestration/orchestrator.py` | PARTIAL | Run live `45b7f575c24441e9aee08c8daa1bb40a` inspecté : `run_id`, `pipeline_run_id`, `mlflow.user`, `git.commit` auto-loggés, params, métriques et artefacts présents ; `Registered models: {}` en live. | Transmettre `dataset_sha256` et `storage_key` à `log_to_mlflow()`, logger explicitement le hash Git, et exécuter `pipeline.py` pour peupler le Registry live. |
| **B. Reproductibilité des entraînements** | `agents/training_agent/training_agent.py`, `requirements.txt`, `requirements-serving.txt` | PARTIAL | Deux entraînements isolés sur `breast_cancer_cleaned.csv` : métriques, prédictions et probabilités strictement identiques (`True` sur les 3). | Vérifier le SHA-256 du dataset avant entraînement et figer un environnement Docker d'entraînement (actuellement seul le Serving a un Dockerfile). |
| **C. Permissions des agents (moindre privilège)** | `agents/*`, `config.py`, `orchestration/orchestrator.py` | PARTIAL | Inspection code : responsabilités séparées en classes distinctes, mais mêmes credentials S3 (`admin`/`secret`) et accès FS/MLflow partagés. | Mettre en place des politiques/tokens distincts par rôle (lecture seule pour QA/Serving, écriture restreinte pour Data/Training) et implémenter `ReleaseAgent`. |
| **D. État partagé entre agents** | `orchestration/orchestrator.py`, `data/processed/manifest.json` | PARTIAL | `Orchestrator` partage `run_id`, `dataset_hash` et chemins en mémoire ; 2 tests `test_orchestrator.py` passés. | Introduire une structure `PipelineState` sérialisée en JSON à chaque étape (statuts, erreurs, `mlflow_run_id`, reprise sur incident). |
| **E. Traçabilité des décisions** | `pipeline.log`, `data/processed/manifest.json`, `reports/validation_report.json`, `agents/validation_agent/validation_agent.py` | PARTIAL | `pipeline.log` et `validation_report.json` conservent horodatage, seuils, métriques et statut `ACCEPTED`. | Ajouter `run_id`, `agent`, `model_version`, `dataset_sha256` et `reason` dans `validation_report.json` et créer un journal d'audit non écrasé entre runs. |
| **F. API FastAPI Serving** | `serving/app.py`, `serving/schemas.py`, `serving/model_loader.py` | PARTIAL | Tests HTTP live sur `uvicorn` (port `18001`) : les 5 endpoints retournent `200`, payload invalide retourne `422` ; modèle servi via `local_joblib` (`Registered models: {}` en live). | Enregistrer un modèle `champion` dans MLflow Registry live pour valider le chargement `mlflow_registry` en réel ; optimiser le cold start d'import MLflow. |
| **G. Communication des 3 services Docker** | `docker-compose.yml`, `Dockerfile.serving`, `requirements-serving.txt` | PARTIAL | `mlops-storage` et `mlops-mlflow` actifs (`Up 12 hours`), connectivité `mlflow -> seaweedfs:8333` prouvée, buckets `mlflow-artifacts` et `mlops-datasets` présents. `mlops-serving` absent. | Builder et démarrer `serving`, ajouter des `healthcheck` réels sur les 3 services, et pré-packager l'image MLflow (éviter `pip install` au boot). |
| **H. Agent QA avancé** | `agents/validation_agent/validation_agent.py`, `tests/test_validation_agent.py`, `requirements.txt` | PARTIAL | 11 tests `ValidationAgent` passés (4 métriques `>= 0.90`). `fairlearn` et `evidently` absents de `.venv` et `requirements.txt`. | Étendre avec comparaison au modèle `champion` (non-régression), tests de robustesse, équité (`fairlearn`), drift (`evidently`) et rapport QA consolidé. |
| **I. Quality Gate et approbation humaine** | `agents/validation_agent/validation_agent.py`, `orchestration/orchestrator.py` | PARTIAL | Blocage automatique vérifié (`test_orchestrator_stops_when_validation_rejects` : modèle non sauvegardé si rejeté). | Ajouter classification du risque, statut `PENDING_APPROVAL`, identité/date/justification d'approbation humaine et verrou technique avant déploiement. |
| **ReleaseAgent (Kubernetes)** | — | NOT_IMPLEMENTED | Absent du dépôt lors de l'inspection. | À concevoir en phase suivante : agent unique autorisé à déployer après approbation humaine enregistrée. |

---

## 3. Résultats des 38 tests automatisés (`pytest`)

Commande exécutée :
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
Résultat observé : **`38 passed, 1 warning in 63.92s`** (conforme à la référence `38 passed`).

Répartition par module :
- `tests/test_data_agent.py` : **13 passed**
- `tests/test_data_quality.py` : **3 passed** (1 `RuntimeWarning` pandas sur `nanops.py` lors du calcul de stats sur colonnes avec `NaN`)
- `tests/test_orchestrator.py` : **2 passed**
- `tests/test_serving_api.py` : **6 passed**
- `tests/test_training_agent.py` : **3 passed**
- `tests/test_validation_agent.py` : **11 passed**

Remarque environnement test : `httpx2` n'est pas installé dans `.venv` (`starlette.testclient.TestClient` ne peut pas être utilisé tel quel sans `httpx2`), et les appels `asyncio.run` / `anyio` dans le sandbox standard bloquent sur la création de sockets Windows ; `test_serving_api.py` contourne proprement ce blocage en testant les endpoints et schémas de façon synchrone.

---

## 4. Résultats des tests de reproductibilité et Serving réel

### Test de reproductibilité (Section B)
Deux exécutions isolées consécutives de `TrainingAgent` sur `data/processed/breast_cancer_cleaned.csv` (`test_size=0.2`, `stratify=y`, `random_state=42`, `RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)`) :
- Run 1 : `accuracy=0.956140350877193`, `precision_malignant=0.9512195121951219`, `recall_malignant=0.9285714285714286`, `f1_malignant=0.9397590361445783`
- Run 2 : valeurs strictement identiques (`Metrics identical: True`, `Preds identical: True`, `Probas exact match: True`).

### Tests HTTP réels de FastAPI Serving (Section F)
Serveur démarré avec `uvicorn serving.app:app --host 127.0.0.1 --port 18001` contre le serveur MLflow actif sur `http://127.0.0.1:5000` :
- `GET /health` → `200` : `{"status": "ok", "model_loaded": true, "model_source": "local_joblib", "model_name": "BreastCancerRandomForest", "model_alias": "champion"}`
- `GET /model/info` → `200` : `model_version="local"`, `run_id=None`, `expected_features` (30 features exactes)
- `POST /model/reload` → `200` : rechargement réussi (`model_source="local_joblib"`)
- `POST /predict` (`SAMPLE_FEATURES`) → `200` : `{"prediction": 0, "diagnosis": "Malignant", "probabilities": {"Malignant": 0.948005, "Benign": 0.051995}, "model_source": "local_joblib", "model_version": "local"}`
- `POST /predict/batch` (2 items) → `200` : `count=2`, 2 prédictions cohérentes
- `POST /predict` (payload incomplet `{"mean radius": 12.0}`) → `422` : rejet Pydantic (`Features manquantes : [...]`)

Constat critique : le chargement réel a basculé sur `local_joblib` car le serveur MLflow live ne contient encore aucun modèle enregistré (`Registered models: {}`). Le chemin `mlflow_registry` en conditions réelles reste donc `NOT_TESTED` sur le serveur live (bien que testé par mock dans `test_serving_api.py`).

---

## 5. Résultats des tests Docker & Infrastructure (Section G)

Inspection des conteneurs et du réseau Docker (`projet4-mlops_default`) :
- `mlops-storage` (`chrislusf/seaweedfs:latest`) : **Up 12 hours**, ports `8333, 8888, 9333` exposés. Connexion S3 vérifiée via `DataAgent.test_connection()` (`True`), buckets présents : `mlflow-artifacts` et `mlops-datasets`.
- `mlops-mlflow` (`python:3.12-slim`) : **Up 12 hours**, port `5000` exposé, UI accessible (`HTTP 200`).
- Connectivité inter-conteneurs : `docker exec mlops-mlflow python -c "urllib.request.urlopen('http://seaweedfs:8333')"` atteint `seaweedfs:8333` (`HTTP 403 Forbidden` S3 attendu), confirmant la résolution DNS et le stockage d'artefacts MLflow vers SeaweedFS (`mlflow-artifacts:/2/45b7f575c24441e9aee08c8daa1bb40a/artifacts`).
- `mlops-serving` (`serving` dans `docker-compose.yml`) : **non construit et non démarré** (`docker ps -a` et `docker images` ne montrent aucune image/conteneur `serving`).

---

## 6. Problèmes techniques identifiés

1. **MLflow Model Registry live vide (`Registered models: {}`)** : le code d'enregistrement (`mlflow.sklearn.log_model` + alias `champion`) existe dans `training_agent.py`, mais aucun run du pipeline n'a été exécuté depuis son ajout ; Serving utilise donc le fallback `local_joblib`.
2. **Lien Dataset ↔ Modèle incomplet dans MLflow** : `Orchestrator` ne transmet pas `self.dataset_hash` (SHA-256) ni `storage_key` à `TrainingAgent.log_to_mlflow()`.
3. **Configuration Docker Compose fragile au démarrage** :
   - Aucun `healthcheck` sur `seaweedfs`, `mlflow` et `serving`.
   - Le service `mlflow` exécute `pip install --no-cache-dir mlflow==3.18.0 boto3` à chaque démarrage de conteneur, ce qui retarde sa disponibilité et provoque un échec initial de `serving` (`depends_on` sans condition `service_healthy`).
4. **Absence d'état partagé structuré et de traçabilité complète** : `validation_report.json` est écrasé à chaque run et ne référence ni `run_id`, ni l'agent, ni le SHA-256 du dataset/modèle, ni la justification textuelle.
5. **Permissions uniquement logiques** : identifiants S3 `admin`/`secret` partagés par tous les agents, pas de séparation de droits ni d'authentification MLflow/FastAPI.
6. **Temps de chargement à froid de `mlflow` (~25 s sous Windows)** : ralentit le démarrage initial d'`uvicorn` lorsque `ModelRegistryLoader.load()` importe `mlflow`.
7. **Dépendances QA manquantes** : `fairlearn` et `evidently` ne sont pas présents dans `requirements.txt` ni `.venv` ; `httpx2` absent pour `starlette.testclient.TestClient`.

---

## 7. Fonctionnalités manquantes (écarts avec le cahier des charges)

- **Traçabilité MLflow & Dataset** : enregistrement du `dataset_sha256`, `storage_key`, `git_commit` explicite et lien `mlflow_run_id` dans `manifest.json`.
- **État partagé persistant** : objet `PipelineState` horodaté par étape avec possibilité d'audit/reprise.
- **Agent QA avancé** :
  - Comparaison automatique contre le modèle `champion` actuel (non-régression).
  - Tests de robustesse (bruit/perturbations).
  - Audit biais/équité avec `fairlearn`.
  - Détection de dérive des données avec `evidently`.
  - Rapport QA unifié par `run_id`.
- **Quality Gate avec approbation humaine** :
  - Niveaux de risque (auto-acceptation faible risque vs validation humaine requise avant production).
  - Enregistrement de la décision humaine (`APPROVED` / `REJECTED`), identité de l'approbateur, horodatage et blocage strict du déploiement sans approbation.
- **ReleaseAgent** : agent dédié au déploiement Kubernetes après validation humaine.
- **Sécurité / moindres privilèges** : séparation des credentials S3 / tokens API par agent.

---

## 8. Corrections recommandées & ordre de priorité

1. **Priorité 1 — Boucler la traçabilité MLflow + Registry live** :
   - Ajouter `dataset_hash`, `dataset_storage_key` et `git_commit` dans `TrainingAgent.log_to_mlflow()` (passés par `Orchestrator`).
   - Exécuter `pipeline.py` contre `mlops-mlflow` pour enregistrer `BreastCancerRandomForest` (`@champion`) et re-tester `GET /model/info` sur `serving` pour confirmer `model_source == "mlflow_registry"`.
2. **Priorité 2 — Stabiliser `docker-compose.yml` et construire `serving`** :
   - Créer un `Dockerfile.mlflow` simple (pré-installant `mlflow==3.18.0 boto3`) et ajouter des `healthcheck` sur `seaweedfs`, `mlflow` et `serving` avec `depends_on: condition: service_healthy`.
   - Construire et démarrer les 3 services (`docker compose up -d --build`) et tester la communication inter-conteneurs.
3. **Priorité 3 — État partagé & journal de décisions** :
   - Introduire une dataclass `PipelineState` dans `orchestration/` persistée dans `reports/runs/<run_id>/state.json` et enrichir `validation_report.json` (`run_id`, `agent`, `dataset_sha256`, `reason`).
4. **Priorité 4 — Étendre `ValidationAgent` vers un Agent QA avancé** :
   - Ajouter comparaison avec le modèle `champion` MLflow, tests de robustesse, puis intégrer `fairlearn` et `evidently` dans un rapport QA consolidé.
5. **Priorité 5 — Quality Gate hybride (approbation humaine) & Permissions / `ReleaseAgent`** :
   - Implémenter le workflow d'approbation humaine (statut, approbateur, horodatage, blocage déploiement) puis concevoir `ReleaseAgent` et des credentials cloisonnés par agent.
