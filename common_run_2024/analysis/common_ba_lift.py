"""Balanced accuracy lift for every model on the common sample (same days, 10:00 to 15:53 ET).

    python common_ba_lift.py H30S_PREDICTIONS H1M_FILE[,H1M_FILE] H5M_RUN[,H5M_RUN...] OUT_CSV

Rows and class rules follow each horizon's shared scorer: 30 s regressions predict up or down
outside a 1 bp dead zone (last_sign uses the plain sign); the 1 min and 5 min classifiers predict the
argmax of p_down, p_flat, p_up. Truth is the 1 bp dead-zone direction of the realised log return.
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

h30, h1m, h5m, out = sys.argv[1], sys.argv[2].split(","), sys.argv[3].split(","), sys.argv[4]
LO, HI = 1800, 22980


def lift(pred, truth):
    if not all((truth == c).any() for c in (-1, 0, 1)):
        return np.nan
    return float(np.mean([(pred[truth == c] == c).mean() for c in (-1, 0, 1)]) - 1 / 3)


def cls(x_bps):
    return np.where(x_bps > 1, 1, np.where(x_bps < -1, -1, 0))


def et(col):
    t = pl.col(col).dt.convert_time_zone("America/New_York")
    return [t.dt.date().cast(pl.Utf8).alias("day"),
            (t.dt.time().cast(pl.Int64) // 10**9 - 34200).alias("sec")]


d30 = (pl.scan_parquet(h30).select("ticker", "date", "t_ns", "session_start_ns", "future_return", "score", "model")
       .filter(pl.col("future_return").is_finite() & pl.col("score").is_finite())
       .with_columns(((pl.col("t_ns") - pl.col("session_start_ns")) // 10**9).alias("sec"),
                     pl.col("date").cast(pl.Utf8).alias("day"))
       .filter(pl.col("sec") % 30 == 0).collect())
d30 = d30.filter(pl.col("model").count().over("ticker", "date", "t_ns") == d30["model"].n_unique())

parts = []
for path in h1m:
    d = (pl.scan_parquet(path).select("timestamp", "instrument_id", "session_id", "model", "p_down", "p_flat", "p_up",
                                      "fwd_logret", "direction")
         .sort("model", "instrument_id", "session_id", "timestamp")
         .filter(pl.int_range(pl.len()).over("model", "instrument_id", "session_id") % 12 == 0)
         .with_columns(et("timestamp")).collect())
    parts.append(d.drop("timestamp", "session_id"))
d1 = pl.concat(parts).unique(["model", "instrument_id", "day", "sec"])

parts = []
for run in h5m:
    d = (pl.read_parquet(Path(run) / "predictions.parquet",
                         columns=["timestamp", "instrument_id", "seconds_since_open", "model", "p_down", "p_flat", "p_up",
                                  "fwd_logret", "direction", "label_valid"])
         .filter(pl.col("label_valid") & (pl.col("seconds_since_open").cast(pl.Int64) % 300 == 0))
         .with_columns(et("timestamp")))
    parts.append(d.select("instrument_id", "model", "p_down", "p_flat", "p_up", "fwd_logret", "direction", "day", "sec"))
d5 = pl.concat(parts).unique(["model", "instrument_id", "day", "sec"])

days = set(d30["day"].unique()) & set(d1["day"].unique()) & set(d5["day"].unique())
keep = lambda d: d.filter(pl.col("day").is_in(sorted(days)) & pl.col("sec").is_between(LO, HI))
rows = []
for (m,), g in keep(d30).group_by("model"):
    s = g["score"].to_numpy() * 1e4
    pred = np.sign(s).astype(int) if m == "last_sign" else cls(s)
    rows.append(dict(horizon="30s", model=m, rows=g.height, bal_acc_lift=lift(pred, cls(np.log1p(g["future_return"].to_numpy()) * 1e4))))
for hz, d in (("1min", keep(d1)), ("5min", keep(d5))):
    for (m,), g in d.group_by("model"):
        pred = np.array([-1, 0, 1])[g.select("p_down", "p_flat", "p_up").to_numpy().argmax(1)]
        rows.append(dict(horizon=hz, model=m, rows=g.height, bal_acc_lift=lift(pred, g["direction"].to_numpy())))
res = pl.DataFrame(rows).sort("horizon", "model")
res.write_csv(out)
print("common days:", len(days))
print(res)
