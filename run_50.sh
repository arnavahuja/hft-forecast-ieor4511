#!/bin/bash
# 50 names over the same H1 2024 window the 20-name run used, so the universe is the only
# thing that changed. Waits for the pull, then trims the config to whatever the manifest holds.
export PATH="/opt/anaconda3/envs/backbone/bin:$PATH"
cd "$(dirname "$0")"

while ! grep -q "PULL DONE" data/pull_30.log 2>/dev/null; do sleep 120; done
echo "== pull finished, $(date '+%H:%M:%S')"

python - <<'PY'
import yaml
cfg = 'data/cfg_ridge_50_h1_s4.yaml'
c = yaml.safe_load(open(cfg))
m = yaml.safe_load(open('data/manifests/sp_2024_5s.yaml'))
entries = m if isinstance(m, list) else m['entries']
have = {e['instrument'] for e in entries if e['dataset'] == 'taq_nbbo_bars'}
wanted = [s.strip() for s in open('symbols.txt') if s.strip()]
ready = [s for s in wanted if s in have]
c['data']['instruments'] = ready
yaml.safe_dump(c, open(cfg, 'w'), sort_keys=False)
print(f"{len(ready)} of {len(wanted)} names pulled:", ", ".join(s for s in wanted if s not in have) or "all")
PY

echo "== 50-name H1 start $(date '+%H:%M:%S')"
python -m hft_forecast.cli ml run data/cfg_ridge_50_h1_s4.yaml \
  && echo "== 50-name H1 OK $(date '+%H:%M:%S')" \
  || echo "== 50-name H1 FAILED $(date '+%H:%M:%S')"
echo "== 50 DONE"
