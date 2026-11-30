#!/usr/bin/env bash
# Deploy Pelican Cycling to Google Cloud Run (Always Free tier defaults).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_NAME="pelican-cycling"
REGION="${2:-us-central1}"
PROJECT_ID="${1:-${GOOGLE_CLOUD_PROJECT:-${DEVSHELL_PROJECT_ID:-}}}"

if [[ -z "${PROJECT_ID}" || "${PROJECT_ID}" == *"walkthrough-project-id"* ]]; then
  PROJECT_ID="$(gcloud config get-value project 2>/dev/null || true)"
fi
if [[ "${PROJECT_ID}" == "(unset)" ]]; then
  PROJECT_ID=""
fi

if ! gcloud auth list --filter=status:ACTIVE --format='value(account)' | grep -q .; then
  echo "Signing into gcloud..."
  gcloud auth login --no-launch-browser
fi

if [[ -z "${PROJECT_ID}" ]]; then
  echo "Available GCP projects:"
  gcloud projects list --format='table(projectId,name)'
  echo ""
  read -rp "Enter target GCP project ID: " PROJECT_ID
fi
if [[ -z "${PROJECT_ID}" ]]; then
  echo "Error: no GCP project ID provided." >&2
  exit 1
fi

gcloud config set project "${PROJECT_ID}" --quiet

echo "Enabling required Google Cloud APIs on ${PROJECT_ID}..."
gcloud services enable \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  artifactregistry.googleapis.com \
  compute.googleapis.com \
  --project "${PROJECT_ID}"

# Fresh GCP projects need the default Compute Engine service account
# granted Cloud Build roles for `gcloud run deploy --source`.
PROJECT_NUM="$(gcloud projects describe "${PROJECT_ID}" --format='value(projectNumber)' 2>/dev/null || true)"
if [[ -n "${PROJECT_NUM}" ]]; then
  BUILD_SA="serviceAccount:${PROJECT_NUM}-compute@developer.gserviceaccount.com"
  for ROLE in roles/cloudbuild.builds.builder roles/serviceusage.serviceUsageConsumer; do
    gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
      --member="${BUILD_SA}" \
      --role="${ROLE}" \
      --condition=None \
      --quiet >/dev/null 2>&1 || true
  done
fi

echo "Building and deploying ${SERVICE_NAME} to Cloud Run (${REGION})..."
gcloud run deploy "${SERVICE_NAME}" \
  --source "${SCRIPT_DIR}" \
  --project "${PROJECT_ID}" \
  --region "${REGION}" \
  --port 8080 \
  --cpu 1 \
  --memory 2Gi \
  --min-instances 0 \
  --max-instances 1 \
  --concurrency 16 \
  --timeout 3600 \
  --cpu-boost \
  --cpu-throttling \
  --allow-unauthenticated \
  --quiet

SERVICE_URL="$(gcloud run services describe "${SERVICE_NAME}" \
  --project "${PROJECT_ID}" \
  --region "${REGION}" \
  --format='value(status.url)')"
echo ""
echo "Live demo URL: ${SERVICE_URL}"
echo "Teardown:      gcloud run services delete ${SERVICE_NAME} --project ${PROJECT_ID} --region ${REGION}"
