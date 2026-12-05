#!/usr/bin/env bash
# Runs on the GPU VM: unpack the repo snapshot, pull the 2024 data from the bucket, run JOB,
# upload the results, then power the VM off so billing stops.
# JOB=h1m runs common_run/run_h1m.py; JOB=h5m runs common_run/run_h5m.sh.
set -uo pipefail
BUCKET="gs://hftf-capstone-1109-taq"
JOB="${JOB:-h1m}"
STAMP="$(date -u +%Y%m%dT%H%MZ)"
OUT="$BUCKET/runs/common_${JOB}${ONLY:+_$ONLY}_$STAMP"
R="$HOME/run"
cd "$R"
trap 'gcloud storage cp "$R/run.log" "$OUT/" 2>/dev/null; gcloud storage rsync -r "$R/repo/data/common_out" "$OUT/summary" 2>/dev/null; gcloud storage rsync -r "$R/repo/data/runs" "$OUT/runs" 2>/dev/null; sudo poweroff' EXIT
{
  echo "== $(date -u) start $JOB"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; free -g | head -2
  python3 -m pip install -q --user uv || exit 1
  export PATH="$HOME/.local/bin:$PATH"
  mkdir -p repo && tar -xzf code.tgz -C repo && cd repo
  uv venv -q --python 3.12 .venv || exit 1
  uv pip install -q --python .venv/bin/python -e ".[ml,wrds]" lightgbm || exit 1
  PY="$PWD/.venv/bin/python"
  "$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
  # The launcher may start the VM before every bar file is in the bucket; wait (up to 4 h) for the marker
  for i in $(seq 1 240); do gcloud storage ls "$BUCKET/us/data/READY_h1m" >/dev/null 2>&1 && break; sleep 60; done
  echo "== $(date -u) pulling data"
  mkdir -p data && gcloud storage rsync -r "$BUCKET/us/data" data 2>&1 | tail -1
  echo "== $(date -u) $(du -sh data/cache | cut -f1) of bars on disk"
  export PYTHONHASHSEED=0 WRDS_USERNAME=cache_only PGPASSFILE=/nonexistent
  if [ "$JOB" = h1m ]; then
    "$PY" common_run/run_h1m.py data/common_out
  else
    PY="$PY" bash common_run/run_h5m.sh data/common_out
  fi
  echo "== $(date -u) done"
} > "$R/run.log" 2>&1
