# Projet 4 — Pipeline MLOps multi-agents

## Introduction

Ce projet réalise un pipeline MLOps pour la classification du cancer du sein. Il automatise l'ingestion et le contrôle des données, l'entraînement, la validation, la traçabilité, l'approbation humaine et la préparation d'une release. L'objectif est de rendre les expériences reproductibles et les critères de promotion explicites.

Le modèle est entraîné sur le jeu Breast Cancer Wisconsin fourni par scikit-learn. Ce travail est pédagogique; ses résultats ne constituent pas un dispositif médical.

## Méthodologie adoptée

L'orchestrateur Python coordonne les composants spécialisés :

1. **DataAgent et DataQuality** récupèrent le dataset depuis le stockage S3, contrôlent les valeurs manquantes, doublons et anomalies, nettoient les données et calculent une empreinte SHA-256.
2. **TrainingAgent** prépare les variables, effectue une séparation stratifiée reproductible, entraîne le modèle et journalise métriques et artefacts dans MLflow.
3. **ValidationAgent** applique les seuils du Quality Gate, compare le candidat au modèle champion et évalue sa robustesse. Fairness et drift sont évalués lorsque des groupes fiables et des données de référence sont fournis.
4. **Orchestrator** gère l'état de chaque exécution et consigne les événements d'audit. Un échec arrête le pipeline.
5. **HumanApprovalStore et ReleaseAgent** vérifient l'approbation signée et peuvent déclencher le workflow GitHub Actions de release.
6. **FastAPI et l'interface React** exposent les exécutions, rapports QA, registre et décisions d'approbation.

La configuration observée utilise un RandomForestClassifier de 100 arbres, profondeur maximale 5, graine 42 et test stratifié de 20 %. L'orchestration est un orchestrateur Python dédié, équivalent fonctionnel à une chaîne d'agents; LangGraph et CrewAI ne sont pas utilisés.

Depuis l'IHM > Pipeline, l'utilisateur charge un CSV. L'API accepte le format canonique du modèle et normalise aussi le format UCI/Kaggle WDBC : noms de variables convertis, id/index retiré, et cible dérivée de diagnosis (M=0, B=1). Le fichier est déposé dans SeaweedFS puis l'orchestrateur lance le run. L'IHM suit les statuts des agents jusqu'au Quality Gate et à l'approbation humaine. La release reste protégée par l'approbation.

## État de l'art et choix techniques

Le système assemble scikit-learn pour l'apprentissage, MLflow pour le suivi d'expériences et le registre, Great Expectations pour la validation des données, Evidently pour le drift, Fairlearn pour les métriques d'équité, FastAPI pour le serving, React pour le tableau de bord et GitHub Actions/Kubernetes pour la release.

SeaweedFS fournit ici le stockage objet compatible S3 à la place de MinIO, avec l'accord de l'enseignant. Les identités Data Agent, Serving et MLflow sont séparées et limitées à leurs buckets. Les credentials administrateur restent confinés au service de stockage.

Fairness reste NOT_EVALUATED sans variable de groupe démographique fiable. Le projet n'utilise pas les caractéristiques médicales comme substitut. Drift reste NOT_TESTED sans dataset historique comparable. Ces statuts sont affichés comme des limites et non comme des évaluations réussies.

## Résultats et discussion

Le run documenté `run_20261208_145922_fa021b5b` a obtenu un Quality Gate PASS. La comparaison utilise le même dataset nettoyé, la même séparation, la même graine et les mêmes paramètres pour les deux pipelines.

Le run du 12 décembre 2026 `run_20261212_150946_ef28efeb` est conservé comme historique : il a passé l'ingestion, Great Expectations, le versionnement SHA-256, l'entraînement et le Quality Gate; le candidat MLflow 9 était en attente d'approbation.

Le 14 décembre 2026, le fichier UCI/Kaggle `data.csv` fourni pour la démonstration a été chargé via l'IHM et traité par le même endpoint d'upload. La normalisation a retiré `id` et la colonne vide, traduit les 30 noms de variables et créé `target` depuis `diagnosis` (M=0, B=1). Les 569 lignes ont passé Data Quality et Great Expectations, l'intégrité SHA-256 et la validation du modèle. Le run `run_20261214_205632_00895a24` a terminé DataAgent, DataQuality, TrainingAgent, ValidationAgent et MLflowAgent. Le Quality Gate est `ACCEPTED`, le rapport QA est `PASS` et le candidat MLflow 11 est `PENDING_APPROVAL`; HumanApproval attend une décision et ReleaseAgent reste bloqué par cette barrière.

| Métrique | Pipeline agentique | Baseline classique |
|---|---:|---:|
| Accuracy | 0,9561 | 0,9561 |
| Précision maligne | 0,9512 | 0,9512 |
| Rappel malin | 0,9286 | 0,9286 |
| F1 malin | 0,9398 | 0,9398 |

Les métriques sont identiques sur les 114 observations de test. Cette expérience confirme la reproductibilité des performances dans cette configuration; elle ne démontre pas que l'orchestration agentique améliore la prédiction. Les bénéfices mesurés portent sur la traçabilité, le versionnement, les contrôles QA et la gouvernance.

Le contrôle de robustesse du run indique un accord de prédictions de 1,0 après bruit contrôlé, une erreur absolue moyenne des probabilités de 0,0031 et une dégradation maximale des métriques de 0,0. L'accord sur les valeurs extrêmes est de 0,6404, au-dessus du seuil configuré de 0,60.

Les vérifications locales du 11 décembre 2026 ont réussi : 88 tests backend, 3 tests frontend, configuration Docker Compose et build frontend. Le build local requiert `NODE_OPTIONS=--openssl-legacy-provider` avec Node 26 et la version actuelle de Webpack.

L'approbation locale antérieure de la version candidate 7 et le candidat 9 du run du 12 décembre sont historiques. Le candidat 11 du run du 14 décembre attend une décision humaine. Aucun rollout Kubernetes ni promotion effective de l'alias champion n'est attesté. Fairness reste NOT_EVALUATED et drift NOT_TESTED, faute de groupe démographique fiable et de jeu de référence.

## Conclusion et perspectives

Le dépôt contient les composants de pipeline, QA, suivi, IHM, approbation et release. Le parcours IHM -> SeaweedFS -> agents -> MLflow -> Quality Gate a été exécuté avec le fichier fourni et s'est arrêté correctement à l'approbation humaine. SeaweedFS est retenu avec l'accord de l'enseignant.

Pour terminer la release, il reste à décider l'approbation du candidat 11, configurer les secrets et endpoints GitHub Actions, provisionner le cluster Kubernetes et le PVC RWX, puis conserver la preuve du rollout. Une mesure réelle de l'équité et du drift demandera des groupes sensibles fiables et un historique représentatif. La présentation en classe et la revue individuelle restent des livrables de l'équipe.
