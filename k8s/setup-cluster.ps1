<#
.SYNOPSIS
  Installs the MLOps stack (SeaweedFS, MLflow, auth bootstrap, Serving prerequisites)
  in the "mlops" namespace of the current kubectl cluster, using the values of .env.

.EXAMPLE
  # From the repository root, with Docker Desktop Kubernetes running:
  powershell -ExecutionPolicy Bypass -File k8s\setup-cluster.ps1

  # If the GHCR packages are private, pass a GitHub token with read:packages:
  powershell -ExecutionPolicy Bypass -File k8s\setup-cluster.ps1 -GhcrUser <github-user> -GhcrToken <token>
#>
param(
    [string]$EnvFile = ".env",
    [string]$ImageRepository = "ghcr.io/alielhamadi37-cyber/pipline_mlops_projet",
    [string]$GhcrUser = "",
    [string]$GhcrToken = "",
    [string]$PipelineReportSyncToken = ""
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

function Invoke-Kubectl {
    & kubectl @args
    if ($LASTEXITCODE -ne 0) { throw "kubectl $($args -join ' ') failed" }
}

# --- Read .env --------------------------------------------------------------
if (-not (Test-Path $EnvFile)) { throw "$EnvFile not found. Copy .env.example to .env and fill it in." }
$envValues = @{}
foreach ($line in Get-Content $EnvFile -Encoding UTF8) {
    $trimmed = $line.Trim()
    if ($trimmed -eq "" -or $trimmed.StartsWith("#") -or -not $trimmed.Contains("=")) { continue }
    $key, $value = $trimmed.Split("=", 2)
    $envValues[$key.Trim()] = $value.Trim().Trim('"').Trim("'")
}
function Get-EnvValue([string]$name, [string]$default = $null) {
    $value = $envValues[$name]
    if ([string]::IsNullOrWhiteSpace($value)) {
        if ($null -ne $default) { return $default }
        throw "$name is empty in $EnvFile"
    }
    return $value
}

$bucket = Get-EnvValue "S3_BUCKET" "mlops-datasets"
$artifactsBucket = Get-EnvValue "MLFLOW_ARTIFACTS_BUCKET" "mlflow-artifacts"
$region = Get-EnvValue "AWS_DEFAULT_REGION" "us-east-1"

# Builds "--from-literal=KEY=VALUE" arguments for kubectl create secret.
function New-LiteralArgs([hashtable]$pairs) {
    $pairs.GetEnumerator() | ForEach-Object { "--from-literal=$($_.Key)=$($_.Value)" }
}
function Set-Secret([string]$name, [hashtable]$pairs) {
    $literals = New-LiteralArgs $pairs
    $yaml = & kubectl create secret generic $name --namespace mlops @literals --dry-run=client -o yaml
    if ($LASTEXITCODE -ne 0) { throw "Could not render secret $name" }
    $yaml | kubectl apply -f - | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "Could not apply secret $name" }
}

Write-Host "== Cluster: $(kubectl config current-context)"
Invoke-Kubectl apply -f k8s/namespace.yaml
Invoke-Kubectl apply -f k8s/release-rbac.yaml

# --- Secrets (values come from .env, never from Git) -------------------------
Set-Secret "seaweedfs-credentials" @{
    SEAWEEDFS_ADMIN_ACCESS_KEY_ID     = Get-EnvValue "SEAWEEDFS_ADMIN_ACCESS_KEY_ID"
    SEAWEEDFS_ADMIN_SECRET_ACCESS_KEY = Get-EnvValue "SEAWEEDFS_ADMIN_SECRET_ACCESS_KEY"
    DATA_AGENT_AWS_ACCESS_KEY_ID      = Get-EnvValue "DATA_AGENT_AWS_ACCESS_KEY_ID"
    DATA_AGENT_AWS_SECRET_ACCESS_KEY  = Get-EnvValue "DATA_AGENT_AWS_SECRET_ACCESS_KEY"
    SERVING_AWS_ACCESS_KEY_ID         = Get-EnvValue "SERVING_AWS_ACCESS_KEY_ID"
    SERVING_AWS_SECRET_ACCESS_KEY     = Get-EnvValue "SERVING_AWS_SECRET_ACCESS_KEY"
    MLFLOW_S3_ACCESS_KEY_ID           = Get-EnvValue "MLFLOW_S3_ACCESS_KEY_ID"
    MLFLOW_S3_SECRET_ACCESS_KEY       = Get-EnvValue "MLFLOW_S3_SECRET_ACCESS_KEY"
    S3_BUCKET                         = $bucket
    MLFLOW_ARTIFACTS_BUCKET           = $artifactsBucket
}
Set-Secret "mlflow-credentials" @{
    AWS_ACCESS_KEY_ID              = Get-EnvValue "MLFLOW_S3_ACCESS_KEY_ID"
    AWS_SECRET_ACCESS_KEY          = Get-EnvValue "MLFLOW_S3_SECRET_ACCESS_KEY"
    AWS_DEFAULT_REGION             = $region
    MLFLOW_ARTIFACTS_BUCKET        = $artifactsBucket
    MLFLOW_AUTH_ADMIN_USERNAME     = Get-EnvValue "MLFLOW_AUTH_ADMIN_USERNAME" "mlops-admin"
    MLFLOW_AUTH_ADMIN_PASSWORD     = Get-EnvValue "MLFLOW_AUTH_ADMIN_PASSWORD"
    MLFLOW_FLASK_SERVER_SECRET_KEY = Get-EnvValue "MLFLOW_FLASK_SERVER_SECRET_KEY"
    MLFLOW_RELEASE_AGENT_USERNAME  = Get-EnvValue "RELEASE_AGENT_MLFLOW_USERNAME"
}
Set-Secret "mlflow-bootstrap-credentials" @{
    MLFLOW_AUTH_ADMIN_USERNAME       = Get-EnvValue "MLFLOW_AUTH_ADMIN_USERNAME" "mlops-admin"
    MLFLOW_AUTH_ADMIN_PASSWORD       = Get-EnvValue "MLFLOW_AUTH_ADMIN_PASSWORD"
    TRAINING_AGENT_MLFLOW_USERNAME   = Get-EnvValue "TRAINING_AGENT_MLFLOW_USERNAME"
    TRAINING_AGENT_MLFLOW_PASSWORD   = Get-EnvValue "TRAINING_AGENT_MLFLOW_PASSWORD"
    VALIDATION_AGENT_MLFLOW_USERNAME = Get-EnvValue "VALIDATION_AGENT_MLFLOW_USERNAME"
    VALIDATION_AGENT_MLFLOW_PASSWORD = Get-EnvValue "VALIDATION_AGENT_MLFLOW_PASSWORD"
    SERVING_MLFLOW_USERNAME          = Get-EnvValue "SERVING_MLFLOW_USERNAME"
    SERVING_MLFLOW_PASSWORD          = Get-EnvValue "SERVING_MLFLOW_PASSWORD"
    RELEASE_AGENT_MLFLOW_USERNAME    = Get-EnvValue "RELEASE_AGENT_MLFLOW_USERNAME"
    RELEASE_AGENT_MLFLOW_PASSWORD    = Get-EnvValue "RELEASE_AGENT_MLFLOW_PASSWORD"
}
$servingSecret = @{
    AWS_ACCESS_KEY_ID             = Get-EnvValue "SERVING_AWS_ACCESS_KEY_ID"
    AWS_SECRET_ACCESS_KEY         = Get-EnvValue "SERVING_AWS_SECRET_ACCESS_KEY"
    SERVING_AWS_ACCESS_KEY_ID     = Get-EnvValue "SERVING_AWS_ACCESS_KEY_ID"
    SERVING_AWS_SECRET_ACCESS_KEY = Get-EnvValue "SERVING_AWS_SECRET_ACCESS_KEY"
    SERVING_MLFLOW_USERNAME       = Get-EnvValue "SERVING_MLFLOW_USERNAME"
    SERVING_MLFLOW_PASSWORD       = Get-EnvValue "SERVING_MLFLOW_PASSWORD"
    RELEASE_AGENT_MLFLOW_USERNAME = Get-EnvValue "RELEASE_AGENT_MLFLOW_USERNAME"
    RELEASE_AGENT_MLFLOW_PASSWORD = Get-EnvValue "RELEASE_AGENT_MLFLOW_PASSWORD"
    APPROVAL_API_TOKEN            = Get-EnvValue "APPROVAL_API_TOKEN"
    APPROVAL_SIGNING_KEY          = Get-EnvValue "APPROVAL_SIGNING_KEY"
    S3_BUCKET                     = $bucket
    MLFLOW_ARTIFACTS_BUCKET       = $artifactsBucket
}
foreach ($optional in "GITHUB_RELEASE_TOKEN", "DATA_UPLOAD_API_TOKEN", "DATA_UPLOAD_MAX_BYTES") {
    if ($envValues[$optional]) { $servingSecret[$optional] = $envValues[$optional] }
}
$syncToken = if ($PipelineReportSyncToken) { $PipelineReportSyncToken } else { $envValues["PIPELINE_REPORT_SYNC_TOKEN"] }
if ($syncToken) { $servingSecret["PIPELINE_REPORT_SYNC_TOKEN"] = $syncToken }
Set-Secret "mlops-serving-secrets" $servingSecret

if ($GhcrToken) {
    $yaml = & kubectl create secret docker-registry ghcr-pull --namespace mlops `
        --docker-server=ghcr.io --docker-username=$GhcrUser --docker-password=$GhcrToken `
        --dry-run=client -o yaml
    $yaml | kubectl apply -f - | Out-Host
}

Invoke-Kubectl create configmap seaweedfs-entrypoint --namespace mlops `
    --from-file=seaweedfs-entrypoint.sh=security/seaweedfs-entrypoint.sh `
    --dry-run=client -o yaml | Out-File -Encoding utf8 "$env:TEMP\seaweedfs-entrypoint.yaml"
Invoke-Kubectl apply -f "$env:TEMP\seaweedfs-entrypoint.yaml"

# --- Workloads --------------------------------------------------------------
Invoke-Kubectl apply -f k8s/seaweedfs.yaml
Write-Host "== Waiting for SeaweedFS..."
Invoke-Kubectl rollout status deployment/seaweedfs --namespace mlops --timeout=300s

(Get-Content k8s/mlflow.yaml -Raw).Replace("ghcr.io/OWNER/REPOSITORY", $ImageRepository) |
    kubectl apply -f - | Out-Host
if ($LASTEXITCODE -ne 0) { throw "Could not apply k8s/mlflow.yaml" }
Write-Host "== Waiting for MLflow..."
# First start on a fresh cluster = image pull (~300 MB) + DB migrations: allow 15 min.
Invoke-Kubectl rollout status deployment/mlflow --namespace mlops --timeout=900s

& kubectl delete job mlflow-auth-bootstrap --namespace mlops --ignore-not-found | Out-Host
(Get-Content k8s/mlflow-auth-bootstrap.yaml -Raw).Replace("ghcr.io/OWNER/REPOSITORY", $ImageRepository) |
    kubectl apply -f - | Out-Host
Write-Host "== Waiting for the MLflow users to be created..."
Invoke-Kubectl wait --for=condition=complete job/mlflow-auth-bootstrap --namespace mlops --timeout=300s

Write-Host ""
Write-Host "Done. SeaweedFS and MLflow are running in namespace 'mlops'." -ForegroundColor Green
Write-Host "Serving is deployed by the 'Release Serving to Kubernetes' workflow."
Write-Host "To use MLflow from this PC:  kubectl port-forward -n mlops service/mlflow 5000:5000"
