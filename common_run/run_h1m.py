"""Common-run driver for the 1 min group: every model on the shared config, then the shared metrics.

For each model it writes a derived config, runs `hftf ml run`, and records the run id. Then it
scores all runs with run_metrics.py twice: with no fees, and with the 30s group's fee schedule
(0.5 bps per side, SEC Section 31 and FINRA TAF on the sell) as a round-trip bps figure.

Usage (repo root): python common_run/run_h1m.py OUT_DIR
"""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).parent
CONFIG = HERE / "h1m_shared40_2024.yaml"
MODELS = [
    {"name": "logit_ridge"},
    {"name": "torch_seq", "params": {"encoder": "gru"}},
]
# ONLY=logit_ridge or ONLY=gru runs one model, so the CPU and GPU parts can go to different VMs
if os.environ.get("ONLY"):
    MODELS = [m for m in MODELS if os.environ["ONLY"] in (m["name"], m.get("params", {}).get("encoder"))]
# 0.5 bps a side, plus the sell-side SEC fee (USD 27.80 per million from 2024-05-22, 8.00 before;
# 27.8 used as the conservative figure) and FINRA TAF (USD 0.000166 a share, under 0.01 bps here)
FEES_30S_SCHEDULE_BPS = 1.0 + 0.278 + 0.01
RUN_ID = re.compile(r"^run ([0-9a-f]{12})\b", re.MULTILINE)


def sh(args: list[str], log: Path) -> str:
    started = time.time()
    proc = subprocess.run(args, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    with log.open("a") as fh:
        fh.write(f"\n== {' '.join(args)} ({time.time() - started:.0f} s, exit {proc.returncode})\n{out}")
    return out


def main() -> None:
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    log = out / "run_h1m.log"
    base = yaml.safe_load(CONFIG.read_text())
    runs = {}
    for model in MODELS:
        label = model.get("params", {}).get("encoder", model["name"])
        cfg = {**base, "model": model, "name": f"{base['name']} / {label}"}
        path = out / f"h1m_{label}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        print(f"{time.strftime('%H:%M:%S')} start {label}", flush=True)
        text = sh([sys.executable, "-m", "hft_forecast.cli", "ml", "run", str(path)], log)
        found = RUN_ID.search(text)
        runs[label] = found.group(1) if found else "FAILED"
        print(f"{time.strftime('%H:%M:%S')} {label} -> {runs[label]}", flush=True)
    (out / "runs.json").write_text(json.dumps(runs, indent=1))
    ok = [r for r in runs.values() if r != "FAILED"]
    if ok:
        for tag, fees in (("nofees", 0.0), ("fees30s", FEES_30S_SCHEDULE_BPS)):
            sh([sys.executable, "run_metrics.py", *ok, "--fees-bps", str(fees),
                "--out", str(out / f"shared_metrics_h1m_{tag}.csv")], log)
    print(f"{time.strftime('%H:%M:%S')} done {runs}", flush=True)


if __name__ == "__main__":
    main()
