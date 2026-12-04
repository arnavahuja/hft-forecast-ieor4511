#!/bin/bash
# Pull all of 2024 for the 50 names in symbols.txt, 5 s grid, quotes and trades, from WRDS TAQ.
# PULL_ARGS=--signed adds the trade-level signed bars (taq_signed_trade_bars).
# N workers, each with its own manifest (the manifest yaml is not safe to share between
# processes); merge_manifests.py joins them into sp_2024_5s afterwards. Re-running resumes:
# cached months are served from disk. caffeinate keeps the Mac awake while it runs.
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../../../../.." && pwd)"
OUT="${OUT_DIR:-$REPO/data/pull_logs}"
N=${N:-5}
cd "$REPO" || exit 1
mkdir -p "$OUT/logs"
split_dir=$(mktemp -d)
awk -v n="$N" -v d="$split_dir" 'NF {print > (d "/w" ((NR-1) % n))}' symbols.txt
for i in $(seq 0 $((N - 1))); do
  (
    while read -r sym; do
      echo "== $sym start $(date '+%F %T')"
      if .venv/bin/python -m hft_forecast.cli data pull-taq "$sym" \
           --manifest "sp_2024_5s_w$i" --start 2024-01-02 --end 2024-12-31 --grid 5s $PULL_ARGS; then
        echo "== $sym OK $(date '+%F %T')"
      else
        echo "== $sym FAILED $(date '+%F %T')"
      fi
    done < "$split_dir/w$i"
    echo "== WORKER $i DONE $(date '+%F %T')"
  ) > "$OUT/logs/${LOG_PREFIX:-w}$i.log" 2>&1 &
  pids="$pids $!"
  sleep 20
done
caffeinate -i & awake=$!
wait $pids
kill $awake
.venv/bin/python "$HERE/merge_manifests.py" "$N"
echo "== ALL DONE $(date '+%F %T')"
