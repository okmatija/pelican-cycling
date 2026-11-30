# Pelican Cycling

[![Run on Google Cloud](https://deploy.cloud.run/button.svg)](https://deploy.cloud.run/?git_repo=https%3A%2F%2Fgithub.com%2Fokmatija%2Fpelican-cycling)

Interactive MuJoCo Studio pelican cycling simulation

Powered by [MuJoCo Studio](https://mujoco.readthedocs.io/) `WebViewer` on
**Google Cloud Run**: physics runs headlessly on CPU inside the container
and 3D rendering runs in each visitor's browser via WebGL 2.0.

## Controls

* **Orbit / Pan / Zoom**: Left-drag / right-drag / scroll wheel
* **Perturb body**: Double-click a body, then `Ctrl` + drag
* **Pause / Play**: `Space` or the top-center HUD button
* **Reset**: `Backspace` or the top-center HUD button

## Deploy to Google Cloud Run (Always Free Defaults)

```bash
gcloud run deploy pelican-cycling \
  --source . \
  --project <YOUR_GCP_PROJECT_ID> \
  --region us-central1 \
  --port 8080 \
  --cpu 1 \
  --memory 2Gi \
  --min-instances 0 \
  --max-instances 1 \
  --concurrency 16 \
  --timeout 3600 \
  --cpu-boost \
  --cpu-throttling \
  --allow-unauthenticated
```

## Teardown

```bash
gcloud run services delete pelican-cycling \
  --project <YOUR_GCP_PROJECT_ID> \
  --region us-central1
```
