#!/usr/bin/env python
"""Leave one feature set out at a time and report what the model loses.

    python run_ablation.py

The h1m round that added trade direction and half-hour lookbacks moved the pooled IC by
-0.0003, which says the 22 new features together add nothing -- but not which ones are
carrying weight and which are dead, because they all went in at once. This script fits the
same folds with each feature set removed in turn, so the drop in IC is that set's marginal
contribution rather than its univariate correlation.

Only `logit_ridge` is fitted: it was the best model of the four and takes ~9 min against
over an hour for a sequence model, so the whole sweep is about one hour.

Edit the SETTINGS block to match the run you are explaining. The dataset is rebuilt per
variant (a different feature list is a different dataset hash) and cached afterwards, so a
second sweep over the same variants is training time only.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml

# ----------------------------------------------------------------- SETTINGS

CONFIG = Path("backend/hft_forecast/ml/horizons/h1m/config.yaml")
SYMBOLS = Path("symbols.txt")
START = "2024-01-02"
END = "2024-06-28"
MANIFEST = "sp_2024_5s"

TRAIN_SESSIONS = 40
TEST_SESSIONS = 10

MODEL = {"name": "logit_ridge"}

# Which feature sets to drop, one per variant. None of them is dropped in the "full" run,
# which is the reference every drop is measured against.
#
# `basic` is not on the list: the `last_sign` baseline reads its f_logret_10 by name and
# train.py gives the baselines no params, so a run without it dies before training. Its
# value is not in doubt anyway -- f_logret_1 is the strongest feature of the 61.
DROP = ["ofi", "quote_dynamics", "trade_flow", "session_context"]

# -------------------------------------------------------------- end SETTINGS

DERIVED = Path("data/ablation_config.yaml")
RUN_ID = re.compile(r"^run ([0-9a-f]{12})\b", re.MULTILINE)


def log(message: str) -> None:
    """One timestamped line."""
    print(f"\n\033[36m[{time.strftime('%H:%M:%S')}] {message}\033[0m", flush=True)


def step(name: str, *args: str) -> str:
    """Run one hftf command, streaming its output, and return what it printed.

    Raises:
        SystemExit: If the command fails, with its exit code.
    """
    log(f"{name}  ·  hftf {' '.join(args)}")
    started = time.time()
    process = subprocess.Popen(
        [sys.executable, "-m", "hft_forecast.cli", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    lines = []
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    code = process.wait()
    if code != 0:
        log(f"FAILED after {time.time() - started:.0f}s — {name}")
        raise SystemExit(code)
    log(f"done in {time.time() - started:.0f}s")
    return "".join(lines)


def instruments() -> list[str]:
    """The symbols that are both wanted and pulled, in symbols.txt order.

    Raises:
        SystemExit: If the manifest holds none of them.
    """
    wanted = [s.strip() for s in SYMBOLS.read_text().splitlines() if s.strip()]
    if not MANIFEST:
        return wanted
    manifest = yaml.safe_load(Path(f"data/manifests/{MANIFEST}.yaml").read_text())
    entries = manifest if isinstance(manifest, list) else manifest["entries"]
    have = {e["instrument"] for e in entries if e["dataset"] == "taq_nbbo_bars"}
    ready = [s for s in wanted if s in have]
    if not ready:
        raise SystemExit(f"manifest {MANIFEST} holds none of {wanted}")
    return ready


def write_config(dropped: str | None) -> Path:
    """The group's config with one feature set removed, written beside the results.

    Raises:
        SystemExit: If ``dropped`` is not one of the configured feature sets.
    """
    config = yaml.safe_load(CONFIG.read_text())
    config["data"] |= {"instruments": instruments(), "start": START, "end": END}
    config["manifest"] = MANIFEST
    if not MANIFEST:
        del config["manifest"]
    config["cv"] |= {"train_sessions": TRAIN_SESSIONS, "test_sessions": TEST_SESSIONS}
    config["model"] = MODEL
    present = {f["name"] for f in config["features"]}
    if dropped is not None:
        if dropped not in present:
            raise SystemExit(f"'{dropped}' is not in the config; it has {sorted(present)}")
        config["features"] = [f for f in config["features"] if f["name"] != dropped]
    config["name"] = f"h1m ablation {dropped or 'full'}"
    out = DERIVED.with_name(f"{DERIVED.stem}_{dropped or 'full'}.yaml")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(config, sort_keys=False))
    return out


def pooled_ic(run_id: str) -> tuple[float, float, int]:
    """The configured model's pooled IC, its t-statistic and the feature count of a run."""
    metrics = json.loads(Path(f"data/runs/{run_id}/ml_metrics.json").read_text())
    for name, block in metrics["models"].items():
        if name.startswith(str(MODEL["name"])):
            pooled = block["pooled"]
            return float(pooled["ic"]), float(pooled["ic_t_stat"]), int(metrics.get("n_folds", 0))
    raise SystemExit(f"run {run_id} holds no {MODEL['name']} block")


def main() -> None:
    """Fit the full set, then each leave-one-out variant, and print what each set is worth."""
    results: list[tuple[str, float, float]] = []
    for number, dropped in enumerate([None, *DROP], start=1):
        label = dropped or "full"
        config = write_config(dropped)
        output = step(f"{number}/{len(DROP) + 1}: without {label}", "ml", "run", str(config))
        match = RUN_ID.search(output)
        if not match:
            raise SystemExit(f"no run id in the output for {label}")
        ic, t_stat, folds = pooled_ic(match.group(1))
        results.append((label, ic, t_stat))
        log(f"{label}: IC {ic:+.4f}  t {t_stat:+.1f}  ({folds} folds)  run {match.group(1)}")

    full = results[0][1]
    log("what each feature set is worth")
    print(f"\n  {'dropped':<18}{'IC':>9}{'change':>10}{'t':>9}")
    print(f"  {'-' * 44}")
    for label, ic, t_stat in results:
        change = "" if label == "full" else f"{ic - full:+.4f}"
        print(f"  {label:<18}{ic:>9.4f}{change:>10}{t_stat:>9.1f}")
    print(
        "\n  A large negative change means the model needs that set. Near zero means the\n"
        "  other sets already carry its information, not that the features are wrong.\n"
    )


if __name__ == "__main__":
    main()
