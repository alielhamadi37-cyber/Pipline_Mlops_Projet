# Déploiement Kubernetes (Docker Desktop / kind)

Le workflow **Release Serving to Kubernetes** déploie l'API Serving dans un cluster
Kubernetes **local** (Docker Desktop, type *kind*). Son API n'écoute que sur
`127.0.0.1` de la machine hôte : le job `deploy` tourne donc sur un
**runner GitHub auto-hébergé** installé sur cette machine.

## 1. Préparer le cluster (une seule fois)

1. Activer Kubernetes dans Docker Desktop (Settings → Kubernetes).
2. Construire l'image MLflow : GitHub → Actions → **Build infrastructure images** → *Run workflow*.
3. Rendre les packages GHCR `serving` et `mlflow` publics (GitHub → profil → Packages →
   package → Package settings → *Change visibility*), **ou** passer un token
   `read:packages` au script (`-GhcrUser`, `-GhcrToken`).
4. Depuis la racine du dépôt, avec un `.env` complet (voir `.env.example`) :

   ```powershell
   powershell -ExecutionPolicy Bypass -File k8s\setup-cluster.ps1
   ```

   Le script crée le namespace `mlops`, les Secrets (à partir du `.env`, rien n'est
   versionné), SeaweedFS, MLflow et les comptes MLflow des agents.

## 2. Installer le runner auto-hébergé (une seule fois)

GitHub → Settings → Actions → Runners → *New self-hosted runner* → Windows.
Lors de `config.cmd`, ajouter le label **`mlops-k8s`**, puis lancer `run.cmd`.
Git Bash doit être installé (`bash --version`).

## 3. Secrets de l'environnement GitHub `production`

| Secret | Valeur |
|---|---|
| `KUBE_CONFIG_BASE64` | `[Convert]::ToBase64String([IO.File]::ReadAllBytes("$HOME\.kube\config"))` — à refaire si le port du cluster change |
| `RELEASE_AGENT_MLFLOW_USERNAME` / `_PASSWORD` | mêmes valeurs que dans `.env` |
| `PIPELINE_REPORT_SYNC_TOKEN` | optionnel (retour de statut vers l'IHM) |

## 4. Produire une version candidate puis la publier

Le pipeline doit enregistrer le modèle dans le MLflow **du cluster** :

```powershell
kubectl port-forward -n mlops service/mlflow 5000:5000      # terminal 1
kubectl port-forward -n mlops service/seaweedfs-s3 8333:8333 # terminal 2
python pipeline.py                                          # terminal 3
```

(arrêter d'abord les conteneurs `mlflow`/`seaweedfs` de docker-compose, qui utilisent les mêmes ports).

Puis GitHub → Actions → **Release Serving to Kubernetes** → *Run workflow* avec
le `run_id` approuvé et sa `model_version`. Le workflow :

1. promeut l'alias MLflow `champion` vers la version approuvée ;
2. déploie l'image Serving (rolling update) et attend que les pods chargent le modèle ;
3. en cas d'échec, restaure l'ancienne révision **et** l'ancien alias.
