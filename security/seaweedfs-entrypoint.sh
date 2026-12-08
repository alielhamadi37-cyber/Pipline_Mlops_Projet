#!/bin/sh
set -eu

: "${SEAWEEDFS_ADMIN_ACCESS_KEY_ID:?SEAWEEDFS_ADMIN_ACCESS_KEY_ID is required}"
: "${SEAWEEDFS_ADMIN_SECRET_ACCESS_KEY:?SEAWEEDFS_ADMIN_SECRET_ACCESS_KEY is required}"
: "${DATA_AGENT_AWS_ACCESS_KEY_ID:?DATA_AGENT_AWS_ACCESS_KEY_ID is required}"
: "${DATA_AGENT_AWS_SECRET_ACCESS_KEY:?DATA_AGENT_AWS_SECRET_ACCESS_KEY is required}"
: "${SERVING_AWS_ACCESS_KEY_ID:?SERVING_AWS_ACCESS_KEY_ID is required}"
: "${SERVING_AWS_SECRET_ACCESS_KEY:?SERVING_AWS_SECRET_ACCESS_KEY is required}"
: "${MLFLOW_S3_ACCESS_KEY_ID:?MLFLOW_S3_ACCESS_KEY_ID is required}"
: "${MLFLOW_S3_SECRET_ACCESS_KEY:?MLFLOW_S3_SECRET_ACCESS_KEY is required}"
: "${S3_BUCKET:?S3_BUCKET is required}"
: "${MLFLOW_ARTIFACTS_BUCKET:?MLFLOW_ARTIFACTS_BUCKET is required}"

validate_credential() {
    case "$1" in
        ""|*[!A-Za-z0-9_-]*)
            echo "S3 credentials may contain only letters, digits, underscores, and hyphens." >&2
            exit 1
            ;;
    esac
}

validate_key_lengths() {
    if [ "${#1}" -lt 20 ] || [ "${#2}" -lt 32 ]; then
        echo "S3 access keys must be at least 20 characters and secrets at least 32." >&2
        exit 1
    fi
}

validate_bucket() {
    case "$1" in
        ""|*[!a-z0-9.-]*)
            echo "S3 bucket names may contain only lowercase letters, digits, dots, and hyphens." >&2
            exit 1
            ;;
    esac
}

for credential in \
    "$SEAWEEDFS_ADMIN_ACCESS_KEY_ID" \
    "$SEAWEEDFS_ADMIN_SECRET_ACCESS_KEY" \
    "$DATA_AGENT_AWS_ACCESS_KEY_ID" \
    "$DATA_AGENT_AWS_SECRET_ACCESS_KEY" \
    "$SERVING_AWS_ACCESS_KEY_ID" \
    "$SERVING_AWS_SECRET_ACCESS_KEY" \
    "$MLFLOW_S3_ACCESS_KEY_ID" \
    "$MLFLOW_S3_SECRET_ACCESS_KEY"
do
    validate_credential "$credential"
done
validate_key_lengths "$SEAWEEDFS_ADMIN_ACCESS_KEY_ID" "$SEAWEEDFS_ADMIN_SECRET_ACCESS_KEY"
validate_key_lengths "$DATA_AGENT_AWS_ACCESS_KEY_ID" "$DATA_AGENT_AWS_SECRET_ACCESS_KEY"
validate_key_lengths "$SERVING_AWS_ACCESS_KEY_ID" "$SERVING_AWS_SECRET_ACCESS_KEY"
validate_key_lengths "$MLFLOW_S3_ACCESS_KEY_ID" "$MLFLOW_S3_SECRET_ACCESS_KEY"

seen_credentials='|'
for credential in \
    "$SEAWEEDFS_ADMIN_ACCESS_KEY_ID" \
    "$SEAWEEDFS_ADMIN_SECRET_ACCESS_KEY" \
    "$DATA_AGENT_AWS_ACCESS_KEY_ID" \
    "$DATA_AGENT_AWS_SECRET_ACCESS_KEY" \
    "$SERVING_AWS_ACCESS_KEY_ID" \
    "$SERVING_AWS_SECRET_ACCESS_KEY" \
    "$MLFLOW_S3_ACCESS_KEY_ID" \
    "$MLFLOW_S3_SECRET_ACCESS_KEY"
do
    case "$seen_credentials" in
        *"|$credential|"*)
            echo "Every SeaweedFS credential must be unique." >&2
            exit 1
            ;;
    esac
    seen_credentials="${seen_credentials}${credential}|"
done

validate_bucket "$S3_BUCKET"
validate_bucket "$MLFLOW_ARTIFACTS_BUCKET"
if [ "$S3_BUCKET" = "$MLFLOW_ARTIFACTS_BUCKET" ]; then
    echo "The datasets and MLflow artifacts buckets must be different." >&2
    exit 1
fi

config_path=/tmp/seaweedfs-s3.json
umask 077
cat > "$config_path" <<EOF
{
  "identities": [
    {
      "name": "seaweedfs-admin",
      "credentials": [{"accessKey": "$SEAWEEDFS_ADMIN_ACCESS_KEY_ID", "secretKey": "$SEAWEEDFS_ADMIN_SECRET_ACCESS_KEY"}],
      "actions": ["Admin"]
    },
    {
      "name": "pipeline-data-agent",
      "credentials": [{"accessKey": "$DATA_AGENT_AWS_ACCESS_KEY_ID", "secretKey": "$DATA_AGENT_AWS_SECRET_ACCESS_KEY"}],
      "actions": ["Read:$S3_BUCKET", "Write:$S3_BUCKET", "List:$S3_BUCKET"]
    },
    {
      "name": "pipeline-serving",
      "credentials": [{"accessKey": "$SERVING_AWS_ACCESS_KEY_ID", "secretKey": "$SERVING_AWS_SECRET_ACCESS_KEY"}],
      "actions": ["Read:$MLFLOW_ARTIFACTS_BUCKET", "List:$MLFLOW_ARTIFACTS_BUCKET"]
    },
    {
      "name": "mlflow-artifacts",
      "credentials": [{"accessKey": "$MLFLOW_S3_ACCESS_KEY_ID", "secretKey": "$MLFLOW_S3_SECRET_ACCESS_KEY"}],
      "actions": ["Read:$MLFLOW_ARTIFACTS_BUCKET", "Write:$MLFLOW_ARTIFACTS_BUCKET", "List:$MLFLOW_ARTIFACTS_BUCKET"]
    }
  ]
}
EOF

weed_bin="$(command -v weed)"
exec "$weed_bin" mini -dir=/data -s3.config="$config_path" -bucket="$S3_BUCKET,$MLFLOW_ARTIFACTS_BUCKET"
