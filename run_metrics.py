#!/usr/bin/env python
"""The three shared metrics of the 2026 cross-group spec, as one CSV row per model.

    python run_metrics.py <run_id> [<run_id> ...] [--fees-bps 0.5]

Reported for every model in each run, including the baselines:

balanced accuracy lift
    Pooled three-class balanced accuracy minus the 1/3 random floor, so the number means the
    same on any market and any dead zone.

IC on non-overlapping rows, with a session-level t
    A 60 s label on a 5 s grid overlaps twelve-fold, so pooling every row counts each move
    twelve times and inflates the t-statistic. One row per horizon per name-session fixes it.
    The t-statistic comes from the spread of per-session ICs, never from the pooled rows.

coverage ratio
    Mean realised return, before costs, of the top decile of |y_hat|, over the round-trip
    taker cost: the full quoted spread plus every fee. Below 1 the forecast does not pay for
    its own execution. The decile and the return both come from the non-overlapping rows, so
    one move is never counted as several trades.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from hft_forecast.analytics import stats as S
from hft_forecast.core import columns as C
from hft_forecast.core.config import Settings
from hft_forecast.core.types import FloatArray
from hft_forecast.ml.base import DIRECTION, FWD_LOGRET, N_CLASSES, SESSION_ID
from hft_forecast.ml.config import ExperimentConfig
from hft_forecast.ml.datasets import FEATURES_DIR
from hft_forecast.ml.evaluate import _spearman
from hft_forecast.ml.train import PREDICTIONS_FILE
from hft_forecast.services.container import Services

BPS = 1e4
TOP_DECILE = 0.9
CLASSES = (-1, 0, 1)
FIELDS = [
    "horizon",
    "market",
    "model",
    "n_names",
    "n_sessions",
    "n_rows_nonoverlap",
    "bal_acc_lift",
    "ic",
    "ic_t",
    "baseline_ic",
    "ic_over_baseline",
    "gross_bps_top_decile",
    "roundtrip_cost_bps",
    "coverage_ratio",
]


def balanced_accuracy_lift(probabilities: FloatArray, truth: FloatArray) -> float:
    """Mean per-class recall minus the random floor; nan when a class is absent."""
    predicted = np.array(CLASSES)[probabilities.argmax(axis=1)]
    recalls = [float((predicted[truth == c] == c).mean()) for c in CLASSES if (truth == c).any()]
    return float(np.mean(recalls) - 1 / N_CLASSES) if len(recalls) == N_CLASSES else float("nan")


def non_overlapping(frame: pl.DataFrame, steps: int) -> pl.DataFrame:
    """One row every `steps` bars within each name-session, so no two labels overlap."""
    position = pl.int_range(pl.len()).over([C.INSTRUMENT, SESSION_ID])
    return frame.sort([C.INSTRUMENT, SESSION_ID, C.TIMESTAMP]).filter(position % steps == 0)


def session_t(frame: pl.DataFrame) -> float:
    """t-statistic of the mean per-session IC, which is the only honest one here."""
    per_session = [
        _spearman(
            group.get_column("y_hat_logret").to_numpy().astype(float),
            group.get_column(FWD_LOGRET).to_numpy().astype(float),
        )
        for (_,), group in frame.group_by([SESSION_ID])
    ]
    return float(S.mean_t_stat(np.array(per_session)))


def coverage(frame: pl.DataFrame, fees_bps: float) -> tuple[float, float, float]:
    """Gross bps of the top decile, the round-trip cost it must clear, and the ratio."""
    y_hat = frame.get_column("y_hat_logret").to_numpy().astype(float)
    realised = frame.get_column(FWD_LOGRET).to_numpy().astype(float)
    spread = frame.get_column(C.SPREAD_BPS).to_numpy().astype(float)
    if not np.isfinite(y_hat).any():
        return float("nan"), float("nan"), float("nan")
    cut = float(np.nanquantile(np.abs(y_hat), TOP_DECILE))
    taken = np.abs(y_hat) >= cut
    # the trade is in the forecast's direction, so the realised return is signed by it
    gross = float(np.nanmean(np.sign(y_hat[taken]) * realised[taken]) * BPS)
    # a round trip pays the full quoted spread, not half: you cross to get in and to get out
    cost = float(np.nanmean(spread[taken])) + fees_bps
    return gross, cost, gross / cost if cost > 0 else float("nan")


def spreads(config: ExperimentConfig, services: Services) -> pl.DataFrame:
    """Per-bar quoted spread in bps, from the dataset the run was built on."""
    directory = Path(services.data.paths.data_dir) / FEATURES_DIR / config.dataset_hash()
    return pl.concat(
        [
            pl.read_parquet(
                directory / f"{name}.parquet",
                columns=[C.TIMESTAMP, C.INSTRUMENT, C.SPREAD_BPS],
            )
            for name in config.data.instruments
        ]
    )


def rows_for(run_id: str, services: Services, fees_bps: float) -> list[dict[str, object]]:
    """One record per model in the run."""
    record = services.store.get(run_id)
    config = ExperimentConfig.model_validate(record.config)
    directory = Path(services.store.run_dir(run_id))
    predictions = pl.read_parquet(directory / PREDICTIONS_FILE).join(
        spreads(config, services), on=[C.TIMESTAMP, C.INSTRUMENT], how="left"
    )
    steps = config.horizon.steps
    baseline = None
    out = []
    for (model,), rows in sorted(predictions.group_by(["model"]), key=lambda kv: str(kv[0])):
        thinned = non_overlapping(rows, steps)
        truth = thinned.get_column(DIRECTION).to_numpy().astype(float)
        probabilities = thinned.select(["p_down", "p_flat", "p_up"]).to_numpy().astype(float)
        y_hat = thinned.get_column("y_hat_logret").to_numpy().astype(float)
        ic = _spearman(y_hat, thinned.get_column(FWD_LOGRET).to_numpy().astype(float))
        gross, cost, ratio = coverage(thinned, fees_bps)
        if str(model).startswith("last_sign"):
            baseline = ic
        out.append(
            {
                "horizon": config.horizon.name,
                "market": "US L1",
                "model": str(model),
                "n_names": len(config.data.instruments),
                "n_sessions": thinned.get_column(SESSION_ID).n_unique(),
                "n_rows_nonoverlap": thinned.height,
                "bal_acc_lift": round(balanced_accuracy_lift(probabilities, truth), 4),
                "ic": round(ic, 4),
                "ic_t": round(session_t(thinned), 1),
                "gross_bps_top_decile": round(gross, 4),
                "roundtrip_cost_bps": round(cost, 3),
                "coverage_ratio": round(ratio, 3),
            }
        )
    for row in out:  # the baseline is only known once every model has been seen
        row["baseline_ic"] = None if baseline is None else round(baseline, 4)
        row["ic_over_baseline"] = (
            None if not baseline else round(float(row["ic"]) / baseline, 2)  # type: ignore[arg-type]
        )
    return out


def main() -> None:
    """Score every run named on the command line and write one CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="run ids")
    parser.add_argument(
        "--fees-bps",
        type=float,
        default=0.0,
        help="per-round-trip commission, exchange fees and taxes, added to the full spread",
    )
    parser.add_argument("--out", default="data/shared_metrics.csv")
    arguments = parser.parse_args()

    services = Services.create(Settings())
    rows = [r for run in arguments.runs for r in rows_for(run, services, arguments.fees_bps)]
    frame = pl.DataFrame(rows).select(FIELDS)
    print(frame)
    Path(arguments.out).parent.mkdir(parents=True, exist_ok=True)
    frame.write_csv(arguments.out)
    print(f"\nwrote {arguments.out}")
    print(json.dumps({"fees_bps": arguments.fees_bps}, indent=0))


if __name__ == "__main__":
    main()
