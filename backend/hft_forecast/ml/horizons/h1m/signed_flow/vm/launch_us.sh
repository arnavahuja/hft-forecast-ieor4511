#!/usr/bin/env bash
# Creates the GPU VM (the cn_l2 create_vm.sh, with more memory: the full-year 50-name dataset
# is about 18 GB in float32), ships a snapshot of the repo through the bucket, and starts
# remote_run_us.sh. The VM uploads its results to the bucket and powers itself off.
# Run from the repo root. CONFIGS (default all three) picks the configs; VM_NAME names the VM,
# so two runs can go at once.
set -uo pipefail
PR="hftf-capstone-1109"
BUCKET="gs://hftf-capstone-1109-taq"
HERE="backend/hft_forecast/ml/horizons/h1m/signed_flow"
CODE="/tmp/hftf_code_$$.tgz"
VM="${VM_NAME:-hftf-us}"
CONFIGS="${CONFIGS:-baseline,signed,signed_split}"
git ls-files -co --exclude-standard | grep -v '^data/' | tar -czf "$CODE" -T -
for attempt in $(seq 1 "${MAX_ATTEMPTS:-30}"); do
  OUT=$(VM_NAME="$VM" L4_MACHINE="${L4_MACHINE:-g2-standard-24}" T4_MACHINE="${T4_MACHINE:-n1-highmem-16}" \
        bash backend/hft_forecast/ml/horizons/h1m/cn_l2/vm/create_vm.sh 2>&1 | grep -E "CREATED|NO_CAPACITY")
  Z=$(echo "$OUT" | awk '/CREATED/{print $2}')
  [ -n "$Z" ] && break
  echo "attempt $attempt: no GPU capacity, retrying in 2 minutes"; sleep 120
done
[ -n "${Z:-}" ] || { echo "gave up"; exit 1; }
echo "$OUT"
ssh_vm() { gcloud compute ssh "$VM" --zone="$Z" --project="$PR" --tunnel-through-iap --command="$1"; }
for i in $(seq 1 15); do ssh_vm 'mkdir -p ~/run' >/dev/null 2>&1 && break; sleep 20; done
gcloud compute scp --zone="$Z" --project="$PR" --tunnel-through-iap "$CODE" "$VM":~/run/code.tgz >/dev/null 2>&1
gcloud compute scp --zone="$Z" --project="$PR" --tunnel-through-iap "$HERE/vm/remote_run_us.sh" "$VM":~/run/remote_run_us.sh >/dev/null 2>&1
ssh_vm 'cd ~/run && ls && chmod +x remote_run_us.sh && (CONFIGS='"$CONFIGS"' setsid nohup ./remote_run_us.sh >/dev/null 2>&1 < /dev/null &); echo launched' 2>&1 | grep -E "code|remote|launched"
echo "vm $VM zone $Z configs $CONFIGS"
