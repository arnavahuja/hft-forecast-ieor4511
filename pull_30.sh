#!/bin/bash
# Pull the 30 names added to reach 50, all of 2024, into the manifest the other 20 are in.
# pull-taq merges per name and month, so re-running it skips what is already there.
export PATH="/opt/anaconda3/envs/backbone/bin:$PATH"
cd "$(dirname "$0")"
while read -r sym; do
  [ -z "$sym" ] && continue
  echo "== $sym start $(date '+%H:%M:%S')"
  if python -m hft_forecast.cli data pull-taq "$sym" \
       --manifest sp_2024_5s --start 2024-01-02 --end 2024-12-31 --grid 5s; then
    echo "== $sym OK $(date '+%H:%M:%S')"
  else
    echo "== $sym FAILED $(date '+%H:%M:%S')"
  fi
done < data/new30.txt
echo "== PULL DONE $(date '+%H:%M:%S')"
