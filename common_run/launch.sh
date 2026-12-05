#!/usr/bin/env bash
# Create a GPU VM in hftf-capstone-1109 (billed to the HPML credit), ship this worktree and start
# remote_run.sh with JOB. Run from the repo root: JOB=h1m VM_NAME=hftf-common-1m bash common_run/launch.sh
set -uo pipefail
PR="hftf-capstone-1109"
JOB="${JOB:-h1m}"
VM="${VM_NAME:-hftf-common-$JOB}"
CODE="/tmp/hftf_common_$$.tgz"
git ls-files -co --exclude-standard | grep -v '^data/' | tar -czf "$CODE" -T -
for attempt in $(seq 1 "${MAX_ATTEMPTS:-30}"); do
  OUT=$(VM_NAME="$VM" GPU="${GPU:-}" L4_MACHINE="${L4_MACHINE:-g2-standard-24}" T4_MACHINE="${T4_MACHINE:-n1-highmem-16}" \
        bash common_run/${CREATE:-create_vm.sh} 2>&1 | grep -E "CREATED|NO_CAPACITY")
  Z=$(echo "$OUT" | awk '/CREATED/{print $2}')
  [ -n "$Z" ] && break
  echo "attempt $attempt: no GPU capacity, retrying in 2 minutes"; sleep 120
done
[ -n "${Z:-}" ] || { echo "gave up"; exit 1; }
echo "$OUT"
ssh_vm() { gcloud compute ssh "$VM" --zone="$Z" --project="$PR" --tunnel-through-iap --command="$1"; }
for i in $(seq 1 15); do ssh_vm 'mkdir -p ~/run' >/dev/null 2>&1 && break; sleep 20; done
gcloud compute scp --zone="$Z" --project="$PR" --tunnel-through-iap "$CODE" "$VM":~/run/code.tgz >/dev/null 2>&1
gcloud compute scp --zone="$Z" --project="$PR" --tunnel-through-iap common_run/remote_run.sh "$VM":~/run/remote_run.sh >/dev/null 2>&1
ssh_vm 'cd ~/run && ls && chmod +x remote_run.sh && (JOB='"$JOB"' ONLY='"${ONLY:-}"' setsid nohup ./remote_run.sh >/dev/null 2>&1 < /dev/null &); echo launched' 2>&1 | grep -E "code|remote|launched"
echo "vm $VM zone $Z job $JOB"
rm -f "$CODE"
