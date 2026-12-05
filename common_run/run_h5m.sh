#!/usr/bin/env bash
# Common-run driver for the 5 min group: the shared benchmark config, then each historical model
# architecture through --model-config. Every variant is built and trained on the shared 40 names,
# calendar 2024, 75 s forward windows and 40/10 rolling sessions, and scored twice: no fees, and
# the 30s group's schedule (0.5 bps a side + SEC Section 31 + FINRA TAF, about 1.288 bps a round trip).
# Usage (repo root): PY=.venv/bin/python REPO=<h5m checkout> MIN=<minute bars> bash run_h5m.sh OUT_DIR
set -uo pipefail
OUT="$1"; mkdir -p "$OUT"
PY="${PY:-python}"
H="${REPO:-.}/backend/hft_forecast/ml/horizons/h5m"
CFG="$H/config_shared_2024.yaml"
MIN="${MIN:-data/manifests/shared40_2024_1min.yaml}"
FINE="${FINE:-data/manifests/sp_2024_5s.yaml}"
FEES_SRC="h30s schedule: 0.5 bps per side, SEC Section 31 USD 27.80/M on sells, FINRA TAF USD 0.000166/share"
run() { echo "== $(date -u) $*"; "$PY" -m hft_forecast.ml.horizons.h5m.shared "$@" 2>&1 | grep -v " info " | tail -40; }
run check-data --config "$CFG" --minute-quotes "$MIN" --label-quotes "$FINE" --out "$OUT/h5m_coverage.json"
for v in base mlp gru lgbm; do
  if [ "$v" = base ]; then extra=(); else extra=(--model-config "$H/config_taq_flow_$v.yaml"); fi
  run build --config "$CFG" ${extra[@]+"${extra[@]}"} --minute-quotes "$MIN" --label-quotes "$FINE" --out "$OUT/h5m_ds_$v"
  run train --config "$CFG" ${extra[@]+"${extra[@]}"} --dataset "$OUT/h5m_ds_$v" --out "$OUT/h5m_run_$v" \
      --fees-bps 0 --taxes-bps 0 --cost-source "explicit zero-fee scenario: full quoted spread only"
  run score --config "$CFG" ${extra[@]+"${extra[@]}"} --predictions "$OUT/h5m_run_$v/predictions.parquet" \
      --out "$OUT/h5m_score_${v}_fees30s" --fees-bps 1.288 --taxes-bps 0 --cost-source "$FEES_SRC"
done
echo "== $(date -u) h5m all done"
