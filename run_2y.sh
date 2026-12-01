#!/bin/bash
# Does a second year of sessions help? 20 names, 2023+2024, every third bar kept so the
# two-year design matrix is the same size as the one-year run that already fit.
export PATH="/opt/anaconda3/envs/backbone/bin:$PATH"
cd "$(dirname "$0")"
until grep -q "pull complete\|== PULL" data/pull_meta2023.log 2>/dev/null \
   || ! pgrep -f "pull-taq --symbol META" > /dev/null; do sleep 60; done
echo "== 2y start $(date '+%H:%M:%S')"
python -m hft_forecast.cli ml run data/cfg_ridge_2y.yaml \
  && echo "== 2y OK $(date '+%H:%M:%S')" \
  || echo "== 2y FAILED $(date '+%H:%M:%S')"
