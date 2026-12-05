#!/usr/bin/env bash
# CPU-only VM (no GPU) for when GPUs are out of stock. The project allows 16 vCPUs in total.
set -uo pipefail
PROJECT="hftf-capstone-1109"; NAME="${VM_NAME:-hftf-cpu}"; MACHINE="${CPU_MACHINE:-n2-highmem-16}"
for z in ${CPU_ZONES:-us-central1-a us-central1-b us-central1-c us-central1-f us-east4-a us-east4-c us-east1-b us-east1-c us-west1-a}; do
  echo "Trying $MACHINE in $z"
  gcloud compute instances create "$NAME" --project="$PROJECT" --zone="$z" --machine-type="$MACHINE" \
    --image-family=pytorch-2-9-cu129-ubuntu-2204-nvidia-580 --image-project=deeplearning-platform-release \
    --boot-disk-size=150GB --boot-disk-type=pd-balanced --no-address --scopes=cloud-platform 2>&1 | grep -v "environment' tag" \
    && { echo "CREATED $z CPU"; exit 0; }
done
echo "NO_CAPACITY"; exit 1
