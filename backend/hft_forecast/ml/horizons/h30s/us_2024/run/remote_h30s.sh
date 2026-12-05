#!/usr/bin/env bash
# Runs on a CPU VM: set up the 30s group's code, copy the raw NBBO days from the bucket, run us_run.py,
# upload the results, power off. CONFIG picks the run: us_smoke_jan.json (9-day trial) or us_full_2024.json.
set -uo pipefail
BUCKET="gs://hftf-capstone-1109-taq"
CONFIG="${CONFIG:-us_smoke_jan.json}"
TAG="${CONFIG%.json}"
OUT="$BUCKET/runs/h30s_${TAG}_$(date -u +%Y%m%dT%H%MZ)"
R="$HOME/h30s"
cd "$R"
trap 'gcloud storage cp "$R/run.log" "$OUT/" 2>/dev/null; gcloud storage rsync -r "$R/runs/out" "$OUT/out" 2>/dev/null; sudo poweroff' EXIT
{
  echo "== $(date -u) start $CONFIG"; nproc; free -g | head -2
  python3 -m pip install -q --user uv || exit 1
  export PATH="$HOME/.local/bin:$PATH"
  uv venv -q --python 3.12 .venv || exit 1
  uv pip install -q --python .venv/bin/python duckdb numpy pandas pyarrow scikit-learn lightgbm \
      torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple || exit 1
  echo "== $(date -u) copying NBBO days"
  mkdir -p data/wrds_nbbo
  if [ "$TAG" = us_smoke_jan ]; then
    for d in 0102 0103 0104 0105 0108 0109 0110 0111 0112; do echo "$BUCKET/us/wrds_nbbo/nbbom_2024$d.parquet"; done \
      | gcloud storage cp -I data/wrds_nbbo/ 2>&1 | tail -1
  else
    gcloud storage rsync "$BUCKET/us/wrds_nbbo" data/wrds_nbbo 2>&1 | tail -1
  fi
  echo "== $(date -u) $(ls data/wrds_nbbo | wc -l) days, $(du -sh data/wrds_nbbo | cut -f1)"
  .venv/bin/python work/us_run.py --config "work/us_configs/$CONFIG" --cache runs/cache --output runs/out \
      --phase all --allow-full-run
  echo "== $(date -u) exit $?"
  ls runs/out
} > "$R/run.log" 2>&1
