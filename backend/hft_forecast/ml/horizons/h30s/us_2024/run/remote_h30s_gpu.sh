#!/usr/bin/env bash
# GPU timing test: same smoke config, but the TCN runs on the L4. Uploads the log and results, then powers off.
set -uo pipefail
BUCKET="gs://hftf-capstone-1109-taq"
CONFIG="${CONFIG:-us_smoke_jan_gpu.json}"; TAG="${CONFIG%.json}"
OUT="$BUCKET/runs/h30s_${TAG}_$(date -u +%Y%m%dT%H%MZ)"
R="$HOME/h30s"; cd "$R"
trap 'gcloud storage cp "$R/run.log" "$OUT/" 2>/dev/null; gcloud storage rsync -r "$R/runs/out" "$OUT/out" 2>/dev/null; sudo poweroff' EXIT
{
  echo "== $(date -u) start $CONFIG"; nproc; free -g | head -2; nvidia-smi --query-gpu=name --format=csv,noheader
  python3 -m pip install -q --user uv || exit 1
  export PATH="$HOME/.local/bin:$PATH"
  [ -x .venv/bin/python ] || uv venv -q --python 3.12 .venv || exit 1
  uv pip install -q --python .venv/bin/python duckdb numpy pandas pyarrow scikit-learn lightgbm torch || exit 1
  .venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
  mkdir -p data/wrds_nbbo
  for d in 0102 0103 0104 0105 0108 0109 0110 0111 0112; do echo "$BUCKET/us/wrds_nbbo/nbbom_2024$d.parquet"; done \
    | gcloud storage cp -I data/wrds_nbbo/ 2>&1 | tail -1
  .venv/bin/python work/us_run.py --config "work/us_configs/$CONFIG" --cache runs/cache --output runs/out \
      --phase all --allow-full-run
  echo "== $(date -u) exit $?"
} > "$R/run.log" 2>&1
