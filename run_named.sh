#!/bin/bash
# The China L2 group's two structural tricks, on our data: a stock embedding and a head per
# name. Three seeds, so the result is comparable to the 3-seed plain GRU ensemble (0.1293).
# The `instrument` feature set changes the dataset hash, so the first run rebuilds the cache.
export PATH="/opt/anaconda3/envs/backbone/bin:$PATH"
cd "$(dirname "$0")"
for s in 42 43 44; do
  echo "== named$s start $(date '+%H:%M:%S')"
  python -m hft_forecast.cli ml run "data/cfg_gru_named$s.yaml" \
    && echo "== named$s OK $(date '+%H:%M:%S')" \
    || echo "== named$s FAILED $(date '+%H:%M:%S')"
done
echo "== NAMED DONE $(date '+%H:%M:%S')"
