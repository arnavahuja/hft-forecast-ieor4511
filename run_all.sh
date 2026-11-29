#!/bin/bash
# Driver for the three heavy jobs, in order of how fast they pay off.
# Each step keeps going if an earlier one fails; its own log says what happened.
export PATH="/opt/anaconda3/envs/backbone/bin:$PATH"
cd "$(dirname "$0")"

stamp() { date '+%Y-%m-%d %H:%M:%S'; }

run() {
  local name="$1" log="$2"; shift 2
  echo "$(stamp)  START  $name  -> $log"
  if "$@" > "$log" 2>&1; then
    echo "$(stamp)  OK     $name"
  else
    echo "$(stamp)  FAILED $name (exit $?) — see $log"
  fi
}

run "gated econ (ridge)" data/gated_econ.log \
    python -m hft_forecast.cli ml econ 172e5804a364 --gate 1.0
run "ablation sweep" data/ablation.log \
    python run_ablation.py
run "full pipeline" data/pipeline_final.log \
    python run_pipeline.py

echo "$(stamp)  ALL DONE"
