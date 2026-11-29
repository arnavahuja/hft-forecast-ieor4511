#!/bin/bash
# Does a second half-year of data help? Same 20 names, same features, ridge only,
# training rows strided 4 so the full-year design matrix fits beside the WRDS pull.
export PATH="/opt/anaconda3/envs/backbone/bin:$PATH"
cd "$(dirname "$0")"
for tag in h1 fy; do
  echo "== $tag start $(date '+%H:%M:%S')"
  python -m hft_forecast.cli ml run "data/cfg_ridge_${tag}_s4.yaml" \
    && echo "== $tag OK $(date '+%H:%M:%S')" \
    || echo "== $tag FAILED $(date '+%H:%M:%S')"
done
echo "== YEARS DONE $(date '+%H:%M:%S')"
