"""Walk-forward runs of the h1m pipeline on each signed-flow config, then the gated econ test.

For every config in ``configs/`` and every model in ``MODELS`` this writes a derived config
(the model swapped in), runs ``hftf ml run`` on it, runs ``hftf ml econ <run> --gate 1.0`` on
the result, and appends a line to ``summary.jsonl``: pooled IC and accuracy per model from the
run, and the econ test's headline lines. Datasets are cached by hash, so each config's
features are built once and shared by its models.

Usage (repo root): python backend/hft_forecast/ml/horizons/h1m/signed_flow/run_models.py OUT_DIR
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
# CONFIGS=baseline,signed runs a subset (the split config needs the flow split bars)
CONFIGS = os.environ.get("CONFIGS", "baseline,signed,signed_split").split(",")
MODELS = [
    {"name": "logit_ridge"},
    {"name": "torch_seq", "params": {"encoder": "gru"}},
]
RUN_ID = re.compile(r"^run ([0-9a-f]{12})\b", re.MULTILINE)
METRIC = re.compile(r"^\s+(\S+@\S+)\s+accuracy ([0-9.]+)\s+IC ([-0-9.na]+)", re.MULTILINE)


def hftf(*args: str, log: Path) -> str:
    started = time.time()
    proc = subprocess.run([sys.executable, "-m", "hft_forecast.cli", *args],
                          capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    with log.open("a") as fh:
        fh.write(f"\n== hftf {' '.join(args)} ({time.time() - started:.0f} s, exit {proc.returncode})\n{out}")
    return out


def main() -> None:
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    log, summary = out / "run_models.log", out / "summary.jsonl"
    for name in CONFIGS:
        base = yaml.safe_load((HERE / "configs" / f"{name}.yaml").read_text())
        for model in MODELS:
            label = model.get("params", {}).get("encoder", model["name"])
            cfg = {**base, "model": model, "name": f"{base['name']} / {label}"}
            path = out / f"{name}_{label}.yaml"
            path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            print(f"{time.strftime('%H:%M:%S')} {name} {label}", flush=True)
            text = hftf("ml", "run", str(path), log=log)
            run = RUN_ID.search(text)
            row = {"config": name, "model": label, "run": run.group(1) if run else "FAILED"}
            for m in METRIC.finditer(text):
                row[f"{m.group(1).split('@')[0]}_ic"] = m.group(3)
                row[f"{m.group(1).split('@')[0]}_accuracy"] = m.group(2)
            if run:
                econ = hftf("ml", "econ", run.group(1), "--gate", "1.0", log=log)
                (out / f"econ_{name}_{label}.txt").write_text(econ)
            with summary.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(row, flush=True)


if __name__ == "__main__":
    main()
