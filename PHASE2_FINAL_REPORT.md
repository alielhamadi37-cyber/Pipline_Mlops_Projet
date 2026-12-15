# Rapport final — Phase 2

## 1. Fonctionnalités réalisées

- Métadonnées de traçabilité ajoutées au run MLflow existant.
- PipelineState sérialisable et persistant par run.
- Journal d'audit JSON Lines avec fsync.
- Validation QA étendue avec comparaison champion, robustesse et rapport consolidé.
- Évaluation Fairness conditionnelle aux groupes fiables transmis explicitement; aucun groupe n'est inféré depuis les caractéristiques médicales.
- Store d'approbation humaine et ReleaseAgent simulé avec verrou d'approbation.
- Dockerfile MLflow préinstallé, healthchecks Compose et dépendances conditionnelles.
- Frontend React relié aux API pour le dashboard, les exécutions, la timeline, les rapports QA, les approbations, l'audit et le Registry.
- Tests unitaires additionnels pour état, transitions, audit, approbation et ReleaseAgent.
- Tests de robustesse numérique, stabilité des prédictions/probabilités, valeurs extrêmes et entrées inhabituelles.
- Quality Gate intégré aux résultats de robustesse avec rapport `qa_report.json` PASS/FAIL.

## Résultats QA de robustesse vérifiés

- Exécution réelle: run `run_20261205_025746_153a3e4e`.
- `qa_report.json`: statut `PASS`.
- Accuracy baseline/perturbée: `0.956140350877193`.
- Precision maligne baseline/perturbée: `0.9512195121951219`.
- Recall maligne baseline/perturbé: `0.9285714285714286`.
- F1 maligne baseline/perturbé: `0.9397590361445783`.
- Accord prédictions baseline vs bruit contrôlé: `1.0`.
- Accord baseline vs valeurs extrêmes: `0.6403508771929824`.
- Accord baseline vs valeurs inhabituelles: `1.0`.
- MAE des probabilités après bruit: `0.003087210739335051`.
- Dégradation maximale des métriques: `0.0`.
- Dataset original inchangé pendant les tests.


## 2. Architecture finale

Orchestrator -> DataAgent -> DataQuality -> versioning SHA-256 -> TrainingAgent -> ValidationAgent -> MLflow/Registry -> approbation humaine signée -> ReleaseAgent / déploiement Kubernetes contrôlé.

## 3. Agents et responsabilités

- DataAgent: dataset et stockage.
- TrainingAgent: entraînement, métriques, artefacts et Registry.
- ValidationAgent: Quality Gate et rapport QA.
- Orchestrator: états, coordination et audit.
- ReleaseAgent: promotion MLflow après qualité et approbation; le workflow Kubernetes est protégé par revue GitHub et RBAC.

## 4. Tests exécutés

Commandes exécutées:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
npm test -- --watchAll=false --runInBand
npm run build
docker compose config --quiet
```
Résultats au dernier contrôle backend: `84 passed`; `docker compose config --quiet`, validation YAML et `pip check` réussissent. Les tests frontend (`3 passed`) et le build React ont été validés précédemment; les avertissements React Hook rapportés sont préexistants.

Après synchronisation des credentials, SeaweedFS, MLflow et Serving ont un healthcheck `healthy`; le conteneur Frontend est démarré et `/app/dashboard` retourne HTTP 200. Serving répond HTTP 200 sur `/health` et charge le champion MLflow v4. L'exécution la plus récente a enregistré la candidate v7 et attend une approbation humaine.

## 5. Preuves d'intégration réelles

Preuves Docker réelles: `docker compose up -d --build` a terminé, les conteneurs SeaweedFS, MLflow et Serving sont démarrés, `mlops-mlflow` et `mlops-storage` sont healthy et `mlops-serving` est healthy. `GET /health` retourne `model_source: mlflow_registry`; `GET /model/info` retourne la version `1`, le run `3891a678fac641b2b490eaa1e07f9236` et la liste exacte des 30 features.

## 6. Fonctionnalités partiellement réalisées

- Fairlearn est intégré dans le contrôle du pipeline, mais reste `NOT_EVALUATED` sur le jeu Breast Cancer fourni, qui ne contient pas de groupe sensible fiable. L'attribut doit être fourni explicitement et est exclu des features du modèle.
- Evidently est intégré au rapport QA et au Quality Gate lorsqu'un jeu de référence est configuré. Sans données historiques comparables, le statut reste `NOT_TESTED`.
- Les approbations sont signées par HMAC avec une clé configurable. Le nom d'approbateur API reste déclaratif; l'environnement GitHub protégé apporte une revue externe au workflow de déploiement, sans établir de lien d'identité avec une approbation API.
- Les permissions MLflow/SeaweedFS existantes sont distinctes par composant; un rôle Kubernetes restreint est fourni mais doit être appliqué par l'administrateur du cluster.

## 7. Limitations

- Des manifests Kubernetes, un rôle RBAC de déploiement restreint et un workflow GitHub Actions avec environnement protégé sont fournis. Le déploiement réel reste à configurer avec un cluster, les endpoints MLflow/SeaweedFS, les secrets et des réviseurs GitHub.
- SeaweedFS reste le stockage S3-compatible retenu à la place de MinIO, avec validation de l'enseignant.
- Le journal d'audit JSON Lines reste append-only logiciel, sans signature cryptographique ni protection système contre une modification administrative; la signature HMAC porte sur les décisions d'approbation.
- Une dérive Evidently ne peut pas être attestée sans données historiques comparables.

## 8. Tableau final

| Fonctionnalité | Statut | Preuve |
|---|---|---|
| MLflow Registry | IMPLEMENTED | API Registry: champion v4, quatre versions; run MLflow `c8b8115b31d24e5b9e1b912d0b991d6c` |
| Métadonnées | IMPLEMENTED | Transmission SHA-256, storage_key, dataset_id/version, git_commit et author dans le run |
| Docker Serving | IMPLEMENTED | Stack démarrée avec Docker Compose; healthcheck Serving healthy; `/health` et `/model/info` interrogés |
| PipelineState | IMPLEMENTED | Fichiers state.json et tests de sauvegarde/reprise |
| Audit Log | IMPLEMENTED | audit.jsonl append-only avec fsync et tests |
| QA avancé | PARTIAL | Fairlearn et Evidently intégrés; données de groupe et référence historique à fournir |
| Human Approval | IMPLEMENTED | Store approvals.jsonl signé HMAC; vérification avant promotion |
| Permissions | PARTIAL | Comptes MLflow/S3 dédiés et RBAC Kubernetes restreint; infrastructure à provisionner |
| ReleaseAgent | PARTIAL | Workflow Kubernetes avec approbation externe GitHub et rollback; cluster non fourni |
| Dashboard frontend | IMPLEMENTED | Pages React reliées aux API Runs, QA, Registry, approbations et audit; `GET /app/runs` 200, 3 tests frontend réussis |

## 9. Comparaison agentique / pipeline classique

La comparaison contrôlée est générée par `python -m scripts.compare_agentic_non_agentic`. Elle prend les métriques du run agentique `run_20261205_172320_adb4e61c`, vérifie que le SHA-256 du dataset est identique, puis entraîne un modèle scikit-learn direct sur le même CSV nettoyé, avec un split stratifié 80/20, la graine `42` et un `RandomForestClassifier` de 100 arbres et profondeur maximale 5.

| Métrique | Pipeline agentique | Baseline classique | Écart |
|---|---:|---:|---:|
| Accuracy | 0.9561 | 0.9561 | 0.0000 |
| Precision maligne | 0.9512 | 0.9512 | 0.0000 |
| Recall maligne | 0.9286 | 0.9286 | 0.0000 |
| F1 maligne | 0.9398 | 0.9398 | 0.0000 |

Les résultats sont identiques sur les 114 observations de test et 30 variables d'entrée. Cela confirme que l'orchestration n'altère pas les performances du modèle lorsque les données et les paramètres sont contrôlés; la valeur ajoutée agentique observée est la traçabilité, le versionnement, les contrôles QA/robustesse et les gates de gouvernance. Cette expérience porte sur un seul dataset, un seul split et un seul algorithme; elle ne mesure pas le temps total d'exécution et ne démontre pas une amélioration statistique de la qualité prédictive.

## 10. Vérification finale de bout en bout

Le 8 décembre 2026, le pipeline complet a été exécuté avec succès après synchronisation des identifiants S3 locaux, activation de l'application Basic Auth MLflow et correction de l'encodage console Windows:

- Run: `run_20261208_145922_fa021b5b`; SHA-256 dataset: `88e2d0ed93d16101853673d436f941f91678f7b2d38c9ebf6a9cd09b925c2970`.
- Ingestion SeaweedFS, contrôle Great Expectations, entraînement, robustesse et Quality Gate: succès (`PASS`).
- Métriques: accuracy `0.9561`, précision maligne `0.9512`, rappel malin `0.9286`, F1 malin `0.9398`.
- Modèle candidat MLflow: version `7`; `state.json` et `approvals.jsonl` indiquent une approbation enregistrée le 8 décembre 2026 à 15:36 UTC. Cette preuve locale ne confirme ni le déploiement Kubernetes ni la promotion effective de l’alias.
- SeaweedFS, MLflow et Serving ont le statut `healthy`; Frontend répond HTTP 200. Serving retourne HTTP 200 sur `/health` et charge le champion depuis le Registry MLflow.
- La clé HMAC a été générée dans le `.env` local non versionné. Aucun secret n'est inclus dans le dépôt.

Le déploiement Kubernetes réel reste en attente d'un kubeconfig/contexte de cluster, du PVC RWX, des endpoints et des secrets de production. Fairness et drift restent non mesurés faute, respectivement, de groupe fiable et de données historiques.

Au contrôle du 11 décembre 2026, aucun résultat de workflow GitHub Actions ni état de rollout Kubernetes n’est fourni dans le dépôt. La release de production reste donc non vérifiée.
