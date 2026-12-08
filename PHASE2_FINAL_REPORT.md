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

Orchestrator -> DataAgent -> DataQuality -> versioning SHA-256 -> TrainingAgent -> ValidationAgent -> MLflow/Registry -> ReleaseAgent local contrôlé.

## 3. Agents et responsabilités

- DataAgent: dataset et stockage.
- TrainingAgent: entraînement, métriques, artefacts et Registry.
- ValidationAgent: Quality Gate et rapport QA.
- Orchestrator: états, coordination et audit.
- ReleaseAgent: déploiement local uniquement après qualité et approbation humaines.

## 4. Tests exécutés

Commandes exécutées:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
npm test -- --watchAll=false --runInBand
npm run build
docker compose config --quiet
```
Résultats: backend `57 passed, 1 warning`; frontend `3 passed`; build React réussi avec trois avertissements préexistants dans `SidebarContent`, `Layout` et `SidebarContext`. `docker compose config --quiet` réussit.

La stack Docker a été reconstruite et les quatre conteneurs sont healthy. Vérifications HTTP réelles: `GET /health` retourne 200; `GET /runs` retourne 4 exécutions; `GET /registry` retourne 4 versions et le champion v4; `GET /dashboard/services` indique Serving, MLflow et SeaweedFS `healthy`; le frontend `/app/runs` retourne 200. Deux anciens runs restent en `VALIDATING`; les deux autres sont `COMPLETED`.

## 5. Preuves d'intégration réelles

Preuves Docker réelles: `docker compose up -d --build` a terminé, les conteneurs SeaweedFS, MLflow et Serving sont démarrés, `mlops-mlflow` et `mlops-storage` sont healthy et `mlops-serving` est healthy. `GET /health` retourne `model_source: mlflow_registry`; `GET /model/info` retourne la version `1`, le run `3891a678fac641b2b490eaa1e07f9236` et la liste exacte des 30 features.

## 6. Fonctionnalités partiellement réalisées

- Fairlearn et Evidently ne sont pas ajoutés faute de variables sensibles fiables ou de jeux temporels de référence.
- L'approbation est implémentée comme store local append-only; elle ne constitue pas une authentification sécurité externe.
- Les permissions restent documentées au niveau Python; aucune séparation IAM réelle n'est fournie.

## 7. Limitations

- Aucun déploiement Kubernetes réel.
- SeaweedFS reste une alternative S3-compatible à MinIO.
- Le journal JSON Lines est append-only logiciel, sans signature cryptographique ni protection système contre une modification administrative.
- Une dérive Evidently ne peut pas être attestée sans données historiques comparables.

## 8. Tableau final

| Fonctionnalité | Statut | Preuve |
|---|---|---|
| MLflow Registry | IMPLEMENTED | API Registry: champion v4, quatre versions; run MLflow `c8b8115b31d24e5b9e1b912d0b991d6c` |
| Métadonnées | IMPLEMENTED | Transmission SHA-256, storage_key, dataset_id/version, git_commit et author dans le run |
| Docker Serving | IMPLEMENTED | Stack démarrée avec Docker Compose; healthcheck Serving healthy; `/health` et `/model/info` interrogés |
| PipelineState | IMPLEMENTED | Fichiers state.json et tests de sauvegarde/reprise |
| Audit Log | IMPLEMENTED | audit.jsonl append-only avec fsync et tests |
| QA avancé | PARTIAL | Robustesse/comparaison et rapport implémentés; Fairness calculée seulement avec groupes fiables explicites; Evidently non intégré |
| Human Approval | IMPLEMENTED | Store approvals.jsonl et tests d'approbation/refus |
| Permissions | PARTIAL | Séparation logique des agents; aucune politique distante distincte |
| ReleaseAgent | IMPLEMENTED | Tests locaux démontrant blocage sans approbation |
| Dashboard frontend | IMPLEMENTED | Pages React reliées aux API Runs, QA, Registry, approbations et audit; `GET /app/runs` 200, 3 tests frontend réussis |
