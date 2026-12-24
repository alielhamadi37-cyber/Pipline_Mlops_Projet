# Durée d'une release Serving

Workflow : `.github/workflows/release.yml`. Mesures relevées sur GitHub Actions et sur le cluster local.

## Mesures

| Étape | Avant (15/12/2026) | Release 1 (24/12/2026) | Release 2 |
|---|---:|---:|---:|
| Installation du client MLflow | 7 min 38 s | 2 min 15 s | à mesurer |
| Téléchargement de l'image | compris dans le rollout | 2 min 33 s | à mesurer |
| Promotion et rollout | 2 min 38 s | 29 s | à mesurer |
| **Job `deploy` complet** | **10 min 58 s** | **6 min 00 s** | à mesurer |

La release 1 crée l'environnement MLflow et remplit le cache de l'image. Les suivantes les réutilisent.

## Causes

- Le paquet `mlflow` complet écrivait environ 23 600 fichiers sur le runner Windows à chaque release.
- Deux images construites avec le même code n'avaient aucune couche en commun : 313 Mo à retélécharger.
- Ce téléchargement comptait dans la limite de 5 minutes du rollout. Le 24/12/2026, une connexion
  instable a ainsi fait échouer une release ; v1 a été restauré automatiquement.

## Ce qui change

- `requirements-release.txt` : client `mlflow-skinny` 3.18.0, versions figées, environnement conservé.
- Cache de build dans GHCR (`serving:buildcache`, jamais déployé) et image Python figée par digest.
- Image téléchargée avant tout changement de l'alias ou du Deployment, avec 5 essais.
- `scripts/report_release_timings.py` : durée de chaque opération dans le résumé du job.

L'approbation humaine, la vérification du `run_id`, la restauration de l'alias, le rollback Kubernetes,
les probes et les tags SHA ne changent pas.
