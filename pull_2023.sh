#!/bin/bash
# 2023 for the original 20 names, into the same manifest as 2024 so one config can span both
# years. None of these 20 split in 2023, so the unadjusted TAQ bars are safe.
export PATH="/opt/anaconda3/envs/backbone/bin:$PATH"
cd "$(dirname "$0")"
while read -r sym; do
  [ -z "$sym" ] && continue
  echo "== $sym start $(date '+%H:%M:%S')"
  if python -m hft_forecast.cli data pull-taq "$sym" \
       --manifest sp_2024_5s --start 2023-01-03 --end 2023-12-29 --grid 5s; then
    echo "== $sym OK $(date '+%H:%M:%S')"
  else
    echo "== $sym FAILED $(date '+%H:%M:%S')"
  fi
done < data/liquid20.txt
echo "== PULL2023 DONE $(date '+%H:%M:%S')"
