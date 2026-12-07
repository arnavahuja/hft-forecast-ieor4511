#!/usr/bin/env bash
# Runs the 30s smoke config on the pull VM while the NBBO pull keeps going (so it never powers off).
# Waits for the 9 January days of the new 16-column pull, copies them in, runs us_run.py, uploads results.
set -uo pipefail
BUCKET="gs://hftf-capstone-1109-taq"
R="$HOME/h30s"; MARK="$HOME/pull/teammate_kit/wrds_nbbo"
DAYS="0102 0103 0104 0105 0108 0109 0110 0111 0112"
OUT="$BUCKET/runs/h30s_us_smoke_jan_v2_$(date -u +%Y%m%dT%H%MZ)"
cd "$R"
{
  echo "== $(date -u) waiting for the new January days"
  for i in $(seq 1 180); do
    missing=0; for d in $DAYS; do [ -f "$MARK/2024$d.uploaded" ] || missing=1; done
    [ $missing = 0 ] && break; sleep 60
  done
  [ $missing = 0 ] || { echo "timed out waiting for days"; exit 1; }
  # keep the first try's files (old 14-column data and its cache) aside rather than deleting them
  [ -d data/wrds_nbbo ] && mv data/wrds_nbbo "data/wrds_nbbo_14col_$(date +%s)"
  [ -d runs ] && mv runs "runs_try1_$(date +%s)"
  mkdir -p data/wrds_nbbo
  for d in $DAYS; do echo "$BUCKET/us/wrds_nbbo/nbbom_2024$d.parquet"; done | gcloud storage cp -I data/wrds_nbbo/ 2>&1 | tail -1
  .venv/bin/python -c "import pyarrow.parquet as pq,glob; f=sorted(glob.glob('data/wrds_nbbo/*.parquet')); print(len(f),'files, columns:',pq.read_schema(f[0]).names)"
  echo "== $(date -u) running us_run.py"
  .venv/bin/python work/us_run.py --config work/us_configs/us_smoke_jan.json --cache runs/cache --output runs/out \
      --phase all --allow-full-run
  echo "== $(date -u) exit $?"
  ls runs/out
} > "$R/smoke2.log" 2>&1
gcloud storage cp "$R/smoke2.log" "$OUT/" 2>/dev/null
gcloud storage rsync -r "$R/runs/out" "$OUT/out" 2>/dev/null
echo "SMOKE2 FINISHED" >> "$R/smoke2.log"
