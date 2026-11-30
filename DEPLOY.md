# Deploy Pelican Cycling on Google Cloud Run

<walkthrough-tutorial-duration duration="3"></walkthrough-tutorial-duration>

Launch your own interactive **Pelican Cycling** server on Google Cloud Run's
Always Free tier (scale-to-zero, `1` vCPU, `2Gi` RAM, max
`1` instance).

## 1. Choose a Google Cloud project

Select an existing GCP project (or create a new one) with billing enabled:

<walkthrough-project-setup billing="true"></walkthrough-project-setup>

## 2. Build and deploy

Click the **Run in Cloud Shell** icon below to enable the required APIs,
build the container, and deploy to Cloud Run (`us-central1`):

```sh
bash ./deploy.sh <walkthrough-project-id/>
```

*(The first build takes ~2 minutes. When it finishes, open the printed
`https://...run.app` link in your browser.)*

## Done

<walkthrough-conclusion-trophy></walkthrough-conclusion-trophy>

Your Cloud Run service scales to zero automatically when idle. To remove
it later:

```sh
gcloud run services delete pelican-cycling --project <walkthrough-project-id/> --region us-central1
```
