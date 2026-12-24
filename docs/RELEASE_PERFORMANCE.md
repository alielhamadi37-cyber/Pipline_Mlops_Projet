# Durée d'une release Serving

Workflow : `.github/workflows/release.yml`. Mesures relevées sur GitHub Actions et sur le cluster local.

## Mesures

| Étape | Avant (15/12/2026) | Release 1 (24/12/2026) | Release 2 (24/12/2026) |
|---|---:|---:|---:|
| Installation du client MLflow | 7 min 38 s | 2 min 15 s | **5 s** |
| Téléchargement de l'image | compris dans le rollout | 2 min 33 s | 34 s |
| Promotion et rollout | 2 min 38 s | 29 s | 26 s |
| **Job `deploy` complet** | **10 min 58 s** | **6 min 00 s** | **1 min 48 s** |
| Construction de l'image (job `build`) | 1 min 22 s | 1 min 44 s | 26 s |

Exécutions GitHub Actions : 49658421371 (avant), 51590217111 (release 1), 51591965447 (release 2).
Les trois ont réussi. Une seule mesure par cas : les durées varient avec la connexion et le PC.

La release 1 crée l'environnement MLflow et remplit le cache de l'image. La release 2 les réutilise :
le code de Serving n'avait pas changé, donc les 12 couches (313 Mo) étaient déjà dans le cluster. Un
changement des dépendances de Serving oblige à retélécharger la couche concernée.

Sur les 34 s de la release 2, 31 s sont l'attente d'un miroir interne de Docker Desktop.

### Détail de la release 2

| Opération | Durée |
|---|---:|
| Port-forward MLflow | 0,7 s |
| Vérification du modèle et alias `champion` | 7,9 s |
| Application du manifeste | 0,9 s |
| Démarrage du conteneur | 1,0 s |
| Démarrage de Python et FastAPI | 3,1 s |
| Import de MLflow, téléchargement et chargement du modèle | 8,4 s |
| Validation de la readinessProbe | 3,5 s |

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
