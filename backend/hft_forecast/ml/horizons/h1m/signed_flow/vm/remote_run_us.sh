#!/usr/bin/env bash
# Runs on the GPU VM: unpack the repo snapshot, pull the 2024 50-name data from the bucket,
# run every signed_flow config with each model (run_models.py), upload the runs and the
# summary, then power the VM off so billing stops.
set -uo pipefail
BUCKET="gs://hftf-capstone-1109-taq"
STAMP="$(date -u +%Y%m%dT%H%MZ)"
CONFIGS="${CONFIGS:-baseline,signed,signed_split}"; export CONFIGS
OUT="$BUCKET/runs/us_signed_flow_${CONFIGS//,/_}_$STAMP"
cd "$HOME/run"
R="$HOME/run"   # the trap runs from wherever the script got to, so every path is absolute
trap 'gcloud storage cp "$R/run.log" "$OUT/" 2>/dev/null; gcloud storage rsync -r "$R/repo/data/signed_flow_runs" "$OUT/summary" 2>/dev/null; gcloud storage rsync -r "$R/repo/data/runs" "$OUT/runs" 2>/dev/null; echo "$OUT" > "$R/last_run.txt"; sudo poweroff' EXIT
{
  echo "== $(date -u) start"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; free -g | head -2
  # the project needs Python 3.12; the image's own Python may be older, so build a venv with uv
  # (from PyPI). torch from PyPI ships its own CUDA runtime for the image's driver.
  python3 -m pip install -q --user uv || exit 1
  export PATH="$HOME/.local/bin:$PATH"
  mkdir -p repo && tar -xzf code.tgz -C repo && cd repo
  uv venv -q --python 3.12 .venv || exit 1
  uv pip install -q --python .venv/bin/python -e ".[ml]" || exit 1
  PY="$PWD/.venv/bin/python"
  "$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
  echo "== $(date -u) pulling data"
  # the bucket's us/ is laid out like the repo root, so the manifest paths resolve as pulled
  mkdir -p data && gcloud storage rsync -r "$BUCKET/us/data" data 2>&1 | tail -1
  echo "== $(date -u) $(du -sh data/cache | cut -f1) of bars on disk"
  export PYTHONHASHSEED=0
  "$PY" backend/hft_forecast/ml/horizons/h1m/signed_flow/run_models.py data/signed_flow_runs
  echo "== $(date -u) done"
} > "$R/run.log" 2>&1
