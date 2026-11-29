#!/usr/bin/env python
"""How hard must the gate be before the forecast pays for its own spread?

The 1x gate still fires ~576 round trips a day on AAPL and pays the half spread on each,
so slippage came to 105% of capital against a 28% gross return. This sweeps the threshold
on the names whose gross edge is closest to the spread and prints what each one costs.

    python run_gate_sweep.py
"""

from __future__ import annotations

import json
from typing import Any

import polars as pl

from hft_forecast.core.config import Settings
from hft_forecast.ml.config import ExperimentConfig
from hft_forecast.ml.sizing import gated_per_name_configs
from hft_forecast.ml.train import PREDICTIONS_FILE
from hft_forecast.services.container import Services

MANIFEST_FILE = "manifest.json"

RUN_ID = "172e5804a364"  # the 20-name H1 ridge run the first economic test used
NAMES = ["AAPL", "AMZN", "GOOG", "TSLA", "AMD"]  # gross edge above 1x the half spread
GATES = [1.0, 2.0, 3.0, 5.0, 8.0]


def value(metrics: dict[str, Any], key: str) -> float | None:
    """One metric out of a book's metrics.json, or None when the engine left it unset."""
    entry = metrics.get(key) or {}
    found = entry.get("value")
    return None if found is None else float(found)


def num(found: float | None) -> str:
    """Two decimals, or n/a."""
    return "n/a" if found is None else f"{found:.2f}"


def pct(found: float | None) -> str:
    """A fraction as a percentage, or n/a."""
    return "n/a" if found is None else f"{found * 100:.2f}"


def main() -> None:
    """Score every (name, gate) pair and print one row each."""
    services = Services.create(Settings())
    record = services.store.get(RUN_ID)
    config = ExperimentConfig.model_validate(record.config)
    directory = services.store.run_dir(RUN_ID)
    predictions = directory / PREDICTIONS_FILE
    label = str(json.loads((directory / MANIFEST_FILE).read_text())["model"])

    print(
        f"{'name':6} {'gate':>5} {'trades':>8} {'gross %':>8} {'net %':>8} "
        f"{'drag':>6} {'sharpe':>8}"
    )
    rows = []
    for gate in GATES:
        for backtest in gated_per_name_configs(
            config, predictions, label, spread_multiple=gate, instruments=NAMES
        ):
            name = backtest.data.instruments[0]
            done = services.execute_run(backtest)
            book = services.store.run_dir(done.id)
            m = json.loads((book / "metrics.json").read_text())
            meta = json.loads((book / "meta.json").read_text())
            trades = (meta.get("metadata") or {}).get("rebalances")
            row = {
                "name": name,
                "gate": gate,
                "trades": trades,
                "gross": value(m, "gross_total_return"),
                "net": value(m, "total_return"),
                "drag": value(m, "cost_drag"),
                "sharpe": done.headline.get("sharpe"),
            }
            rows.append(row)
            print(
                f"{name:6} {gate:5.1f} {trades or 0:8} "
                f"{pct(row['gross']):>8} {pct(row['net']):>8} "
                f"{num(row['drag']):>6} {num(row['sharpe']):>8}",
                flush=True,
            )
    pl.DataFrame(rows).write_csv("data/gate_sweep.csv")
    print("\nwrote data/gate_sweep.csv")


if __name__ == "__main__":
    main()
