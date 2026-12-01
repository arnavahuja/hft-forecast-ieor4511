#!/bin/bash
# Two questions, back to back on the same H1 2024 dataset:
#   1. what does bar_stride 3 cost on its own (the two-year run used it, the others did not)
#   2. does a 3-seed GRU ensemble close the gap to ridge, as it did for the China L2 group
# Seed 42 of the GRU already ran as fb755147e0ff, so only 43 and 44 are trained here.
export PATH="/opt/anaconda3/envs/backbone/bin:$PATH"
cd "$(dirname "$0")"
for cfg in cfg_ridge_h1_bar3 cfg_gru_seed43 cfg_gru_seed44; do
  echo "== $cfg start $(date '+%H:%M:%S')"
  python -m hft_forecast.cli ml run "data/$cfg.yaml" \
    && echo "== $cfg OK $(date '+%H:%M:%S')" \
    || echo "== $cfg FAILED $(date '+%H:%M:%S')"
done
echo "== NEXT DONE $(date '+%H:%M:%S')"
