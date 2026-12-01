#!/usr/bin/env python
"""Does the 60 s forecast pay for *when* to trade, rather than what to hold?

The China L2 group's one positive economic result: a parent order that a desk must do anyway
is sliced at fixed decision points, and the forecast decides whether to run ahead of the TWAP
path or fall behind it. Every policy trades the same quantity, so fees and the spread cancel
and only the price differs. This repeats that test on US L1.

    python run_execution.py [run_id]

Mechanics follow `cn_l2/backtest_execution.py` as its README describes them: decision points
every 2 minutes, run ahead or fall behind by at most K slices, act only when |forecast| is
above its median, finish at the last decision point, and score buy and sell parents together
so market drift cancels. The control repeats it with the forecast shuffled within an
instrument, which keeps how often the policy acts but removes the information.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

from hft_forecast.core import columns as C
from hft_forecast.core.config import Settings
from hft_forecast.ml.base import SESSION_ID
from hft_forecast.ml.config import ExperimentConfig
from hft_forecast.ml.datasets import FEATURES_DIR
from hft_forecast.ml.train import PREDICTIONS_FILE
from hft_forecast.services.container import Services

RUN_ID = "0474f6896db4"  # the 20-name H1 2024 ridge run the pipeline reported
POINT_SECONDS = 120.0  # decision points, as in their study
GATES = (1, 2, 4, 8)  # K: how many slices the schedule may run ahead or fall behind
BPS = 1e4


def parents(frame: pl.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """One (prices, forecasts) pair per instrument-session, at the decision points only."""
    rows = frame.filter(pl.col(C.MID).is_not_null()).sort([C.INSTRUMENT, SESSION_ID, C.TIMESTAMP])
    # by position, not by a clock modulus: a dataset built with `bar_stride` keeps bars at
    # 5, 20, 35 s ... so no bar is ever a whole number of 2 minutes into the session
    spacing = float(
        rows.select(pl.col("seconds_since_open").diff().over([C.INSTRUMENT, SESSION_ID]))
        .drop_nulls()
        .to_series()
        .median()
    )
    every = max(round(POINT_SECONDS / spacing), 1)
    points = rows.filter(pl.int_range(pl.len()).over([C.INSTRUMENT, SESSION_ID]) % every == 0)
    out = []
    for (_, _), group in points.group_by([C.INSTRUMENT, SESSION_ID], maintain_order=True):
        if group.height < 20:  # a half day or a gap: not a parent order anyone would slice
            continue
        out.append(
            (
                group.get_column(C.MID).to_numpy().astype(float),
                group.get_column("y_hat_logret").to_numpy().astype(float),
            )
        )
    return out


def steered(prices: np.ndarray, signal: np.ndarray, gate: float, k: int) -> float:
    """Average fill price of the steered schedule; it trades the same total as TWAP.

    `signal` is already signed for the side being traded: positive means trading now is
    favourable, so the schedule runs ahead.
    """
    n = len(prices)
    filled = np.zeros(n)
    done = 0
    for i in range(n):
        if i == n - 1:
            quantity = n - done
        else:
            lag = done - i  # slices ahead of (or behind) where TWAP would be
            act = abs(signal[i]) > gate
            quantity = 1
            if act and signal[i] > 0 and lag < k:
                quantity = 2
            elif act and signal[i] < 0 and lag > -k:
                quantity = 0
            quantity = min(quantity, n - done)
        filled[i] = quantity
        done += quantity
    return float(filled @ prices / n)


def savings(book: list[tuple[np.ndarray, np.ndarray]], k: int) -> np.ndarray:
    """Saving in bps of the parent, one per parent order.

    A buy and a sell of the same schedule are scored together: drift helps one and hurts the
    other, so what is left is the timing.
    """
    rows = []
    for prices, forecast in book:
        gate = float(np.median(np.abs(forecast)))
        twap = float(prices.mean())
        buy = steered(prices, forecast, gate, k)
        sell = steered(prices, -forecast, gate, k)
        # a buy saves by paying less than TWAP, a sell by receiving more
        rows.append(((twap - buy) + (sell - twap)) / 2 / twap * BPS)
    return np.array(rows)


def summary(values: np.ndarray) -> tuple[float, float, float]:
    """Mean, t-statistic and share positive."""
    error = values.std(ddof=1) / np.sqrt(len(values))
    return float(values.mean()), float(values.mean() / error), float((values > 0).mean())


def main() -> None:
    """Score the steered schedule against TWAP for every K, with a shuffled control."""
    run_id = sys.argv[1] if len(sys.argv) > 1 else RUN_ID
    services = Services.create(Settings())
    record = services.store.get(run_id)
    config = ExperimentConfig.model_validate(record.config)
    directory = Path(services.store.run_dir(run_id))

    predictions = (
        pl.read_parquet(directory / PREDICTIONS_FILE)
        .filter(~pl.col("model").str.starts_with("zero"))
        .filter(~pl.col("model").str.starts_with("last_sign"))
        .select([C.TIMESTAMP, C.INSTRUMENT, "y_hat_logret"])
    )
    features = Path(services.data.paths.data_dir) / FEATURES_DIR / config.dataset_hash()
    mids = pl.concat(
        [
            pl.read_parquet(
                features / f"{name}.parquet",
                columns=[C.TIMESTAMP, C.INSTRUMENT, C.MID, "seconds_since_open", SESSION_ID],
            )
            for name in config.data.instruments
        ]
    )
    frame = predictions.join(mids, on=[C.TIMESTAMP, C.INSTRUMENT], how="inner")
    book = parents(frame)
    print(f"run {run_id}   {len(book)} parent orders over {len(config.data.instruments)} names")
    print(f"{'K':>3} {'steered':>9} {'shuffled':>9} {'excess':>9} {'t':>7} {'% positive':>11}")

    rng = np.random.default_rng(0)
    # shuffled within the parent: the schedule acts exactly as often, on the same magnitudes,
    # with the information removed. A forced finish at the last point tilts even a random
    # schedule, so the paired excess over this control is the only number worth reading.
    shuffled = [(prices, rng.permutation(forecast)) for prices, forecast in book]
    for k in GATES:
        real, control = savings(book, k), savings(shuffled, k)
        mean, _, _ = summary(real)
        base, _, _ = summary(control)
        excess, t_stat, positive = summary(real - control)
        print(f"{k:3} {mean:9.3f} {base:9.3f} {excess:9.3f} {t_stat:7.2f} {positive * 100:10.1f}%")


if __name__ == "__main__":
    main()
