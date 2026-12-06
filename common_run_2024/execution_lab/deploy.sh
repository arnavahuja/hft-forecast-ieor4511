#!/usr/bin/env bash
# Deploy HFT Forecast Replay (the three-horizon Execution Lab) to Cloud Run.
#   ./deploy.sh VISUALIZER_DIR TAPES_DIR QUOTES_BY_DAY_DIR RESULTS_DIR [user:a@columbia.edu ...]
# RESULTS_DIR is replay_all.py's output (summary.csv and one folder of days.csv per model and setting).
#   PUBLIC=1 ./deploy.sh ...                (no sign-in, service "hft", prices hidden: XLAB_PUBLIC=1)
#   PUBLIC=1 SHOW_PRICES=1 ./deploy.sh ...  (no sign-in, with the bid, ask and fills)
# The quotes are licensed WRDS data. The team view is behind Google sign-in (IAP): only the accounts
# given here and the project owner can open it. With prices hidden, no price ever reaches the browser.
set -euo pipefail
PROJECT=${PROJECT:-hftf-capstone-1109}
REGION=${REGION:-us-central1}
PUBLIC=${PUBLIC:-0}
SHOW_PRICES=${SHOW_PRICES:-0}
if [ "$PUBLIC" = 1 ]; then SERVICE=${SERVICE:-hft}; else SERVICE=${SERVICE:-execution-lab}; fi
LAB=$1 TAPES=$2 QUOTES=$3 RESULTS=$4
shift 4
HERE=$(cd "$(dirname "$0")" && pwd)
CTX=$(mktemp -d)
trap 'rm -rf "$CTX"' EXIT
mkdir -p "$CTX/lab" "$CTX/data"
cp -R "$LAB/hft" "$CTX/lab/hft"
cp -R "$TAPES" "$CTX/data/tapes"
cp -R "$QUOTES" "$CTX/data/quotes"
cp "$RESULTS/summary.csv" "$CTX/data/summary.csv"
for d in "$RESULTS"/*/; do  # days.csv only: trades.csv has fill prices
    [ -f "$d/days.csv" ] && mkdir -p "$CTX/data/results/$(basename "$d")" && cp "$d/days.csv" "$CTX/data/results/$(basename "$d")/"
done
mkdir -p "$CTX/data/diagnostics"  # diagnostics.py tables (committed, no prices)
cp "$HERE"/../results/execution_lab/diagnostics/*.csv "$CTX/data/diagnostics/" 2>/dev/null || true
cp "$HERE/Dockerfile" "$HERE/lab.py" "$HERE/app.py" "$HERE/index.html" "$CTX/"
find "$CTX" -name __pycache__ -prune -exec rm -rf {} +

COMMON=(--source "$CTX" --project "$PROJECT" --region "$REGION" --memory 2Gi --cpu 2 --timeout 3600
        --min-instances 0 --max-instances 2 --concurrency 10 --quiet)
if [ "$PUBLIC" = 1 ]; then
    # The page is also served through Firebase Hosting (hft-lab.web.app), which cannot proxy WebSockets,
    # so the browser opens the replay stream on the service's own run.app host.
    WS_HOST=$(gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" \
        --format 'value(status.url)' 2>/dev/null | sed 's#^https://##')
    gcloud run deploy "$SERVICE" "${COMMON[@]}" --allow-unauthenticated \
        --set-env-vars "XLAB_PUBLIC=$([ "$SHOW_PRICES" = 1 ] && echo 0 || echo 1)${WS_HOST:+,XLAB_WS_HOST=$WS_HOST}"
    gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" --format 'value(status.url)'
    exit 0
fi
gcloud beta run deploy "$SERVICE" "${COMMON[@]}" --no-allow-unauthenticated --iap

NUM=$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')
gcloud run services add-iam-policy-binding "$SERVICE" --project "$PROJECT" --region "$REGION" \
    --member "serviceAccount:service-$NUM@gcp-sa-iap.iam.gserviceaccount.com" --role roles/run.invoker --quiet >/dev/null
for m in "user:$(gcloud config get-value account 2>/dev/null)" "$@"; do
    gcloud beta iap web add-iam-policy-binding --project "$PROJECT" --resource-type cloud-run \
        --service "$SERVICE" --region "$REGION" --member "$m" --role roles/iap.httpsResourceAccessor --quiet >/dev/null
    echo "access: $m"
done
gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" --format 'value(status.url)'
