"""Per-name edges and breakeven costs for the three horizons, on the shared non-overlapping rows.

    python per_name_breakeven.py --h30s oos_predictions.parquet --h1m gru.parquet[,lr.parquet] \
        --bars5s DIR --h5m run_dir[,run_dir...] OUT_DIR [--fees-bps 1.288]

Each horizon is reduced to the same frame (name, session, timestamp, model, yhat, y, spread) on the
rows its shared scorer uses:
  * 30s: one row per name every 30 s from the open (score_h30s_shared.py)
  * 1 min: every 12th 5 s bar within each name-session (common_1min/run_metrics.py); the quoted
    spread is joined from the 5 s NBBO bars the 1 min dataset was built from
  * 5 min: seconds_since_open divisible by 300 (h5m/shared/metrics.py)
y and yhat are log returns. For every model it writes:
  * per_name.csv: per name, the top decile of |yhat| within that name, its gross edge (bps), the
    mean full spread of those rows, coverage (gross over spread plus fees) and the breakeven fee
    (gross minus spread: the most an execution could pay in fees per round trip and still break even)
  * tail_curve.csv: pooled across names, gross edge and spread for the top 50%, 20%, 10%, 5%, 1%
    and 0.1% of |yhat|, to show whether the strongest forecasts ever pay for the spread
"""
import argparse
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import spearmanr

TAILS = (0.5, 0.2, 0.1, 0.05, 0.01, 0.001)


def h30s(path):
    d = pl.read_parquet(path, columns=["ticker", "date", "t_ns", "session_start_ns", "future_return",
                                       "spread_bps", "score", "model"])
    d = d.filter(pl.col("future_return").is_finite() & pl.col("score").is_finite())
    d = d.filter((pl.col("t_ns") - pl.col("session_start_ns")) % (30 * 10**9) == 0)
    n = d["model"].n_unique()
    d = d.filter(pl.col("model").count().over("ticker", "date", "t_ns") == n)
    return d.select(pl.lit("30s").alias("horizon"), pl.col("model"), pl.col("ticker").alias("name"),
                    pl.col("date").cast(pl.Utf8).alias("session"), pl.col("t_ns").alias("t"),
                    pl.col("date").cast(pl.Utf8).alias("day"),
                    ((pl.col("t_ns") - pl.col("session_start_ns")) // 10**9).cast(pl.Int64).alias("sec"),
                    pl.col("score").alias("yhat"), pl.col("future_return").log1p().alias("y"),
                    pl.col("spread_bps").alias("spread"))


def bar_spreads(bars_dir):
    parts = []
    for f in sorted(Path(bars_dir).glob("*.parquet")):
        b = pl.read_parquet(f)
        tcol = next(c for c in ("timestamp", "ts", "time") if c in b.columns)
        parts.append(b.select(pl.col(tcol).alias("timestamp"), pl.lit(f.stem).alias("instrument_id"),
                              pl.col("spread_bps")))
    out = pl.concat(parts)
    return out.with_columns(pl.col("timestamp").dt.cast_time_unit("us").dt.replace_time_zone("UTC")
                            if out["timestamp"].dtype.time_zone is None else
                            pl.col("timestamp").dt.cast_time_unit("us").dt.convert_time_zone("UTC"))


def h1m(paths, bars_dir, steps=12):
    spreads = bar_spreads(bars_dir)
    out = []
    for path in paths:
        d = pl.scan_parquet(path).select("timestamp", "instrument_id", "session_id", "model",
                                         "y_hat_logret", "fwd_logret")
        d = d.with_columns(pl.col("timestamp").dt.cast_time_unit("us").dt.convert_time_zone("UTC"))
        d = d.sort("model", "instrument_id", "session_id", "timestamp")
        d = d.filter(pl.int_range(pl.len()).over("model", "instrument_id", "session_id") % steps == 0)
        d = d.collect().join(spreads, on=["timestamp", "instrument_id"], how="left")
        out.append(d.select(pl.lit("1min").alias("horizon"), pl.col("model"),
                            pl.col("instrument_id").alias("name"),
                            pl.col("session_id").cast(pl.Utf8).alias("session"),
                            pl.col("timestamp").dt.epoch("ns").alias("t"),
                            pl.col("timestamp").dt.convert_time_zone("America/New_York").dt.date().cast(pl.Utf8).alias("day"),
                            (pl.col("timestamp").dt.convert_time_zone("America/New_York").dt.time().cast(pl.Int64) // 10**9 - 34200).alias("sec"),
                            pl.col("y_hat_logret").alias("yhat"), pl.col("fwd_logret").alias("y"),
                            pl.col("spread_bps").alias("spread")))
    # the baselines are in every run's file: keep one copy
    return pl.concat(out).unique(["model", "name", "t"], keep="first", maintain_order=True)


def h5m(dirs):
    out = []
    for run in dirs:
        d = pl.read_parquet(Path(run) / "predictions.parquet",
                            columns=["timestamp", "instrument_id", "session_id", "seconds_since_open",
                                     "model", "y_hat_logret", "fwd_logret", "spread_bps"])
        d = d.filter(pl.col("seconds_since_open").cast(pl.Int64) % 300 == 0)
        out.append(d.select(pl.lit("5min").alias("horizon"), pl.col("model"),
                            pl.col("instrument_id").alias("name"),
                            pl.col("session_id").cast(pl.Utf8).alias("session"),
                            pl.col("timestamp").dt.epoch("ns").alias("t"),
                            pl.col("timestamp").dt.convert_time_zone("America/New_York").dt.date().cast(pl.Utf8).alias("day"),
                            (pl.col("timestamp").dt.convert_time_zone("America/New_York").dt.time().cast(pl.Int64) // 10**9 - 34200).alias("sec"),
                            pl.col("y_hat_logret").alias("yhat"), pl.col("fwd_logret").alias("y"),
                            pl.col("spread_bps").alias("spread")))
    return pl.concat(out).unique(["model", "name", "t"], keep="first")


def edge(yhat, y, spread, keep):
    sel = np.abs(yhat) >= np.quantile(np.abs(yhat), keep)
    gross = float(np.mean(np.sign(yhat[sel]) * y[sel]) * 1e4)
    return gross, float(np.nanmean(spread[sel])), int(sel.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h30s")
    ap.add_argument("--h1m")
    ap.add_argument("--bars5s")
    ap.add_argument("--h5m")
    ap.add_argument("out")
    ap.add_argument("--fees-bps", type=float, default=1.288)
    ap.add_argument("--common", action="store_true",
                    help="keep only days every horizon tested and 10:00 to 15:53 ET (seconds 1800 to 22980)")
    a = ap.parse_args()
    frames = []
    if a.h30s:
        frames.append(h30s(a.h30s))
    if a.h1m:
        frames.append(h1m(a.h1m.split(","), a.bars5s))
    if a.h5m:
        frames.append(h5m(a.h5m.split(",")))
    df = pl.concat(frames).filter(pl.col("yhat").is_finite() & pl.col("y").is_finite())
    if a.common:
        days = None
        for (hz,), g in df.group_by("horizon"):
            d = set(g["day"].unique().to_list())
            days = d if days is None else days & d
        df = df.filter(pl.col("day").is_in(sorted(days)) & pl.col("sec").is_between(1800, 22980))
        print("common days:", len(days))
    names, tails, pooled = [], [], []
    for (hz, model), g in df.group_by("horizon", "model", maintain_order=True):
        yh, y, sp = (g[c].to_numpy().astype(float) for c in ("yhat", "y", "spread"))
        gross, spread, n = edge(yh, y, sp, 0.9)
        daily = np.array([spearmanr(d["yhat"], d["y"]).statistic for _, d in g.group_by("day")
                          if d.height > 2 and d["yhat"].n_unique() > 1], dtype=float)
        daily = daily[np.isfinite(daily)]
        pooled.append(dict(horizon=hz, model=model, rows=len(g), days=g["day"].n_unique(),
                           ic=float(spearmanr(yh, y).statistic) if np.ptp(yh) > 0 else np.nan,
                           ic_t=float(daily.mean() / (daily.std(ddof=1) / np.sqrt(len(daily)))) if len(daily) > 2 else np.nan,
                           spread_missing=float(np.isnan(sp).mean()),
                           gross_bps=gross, spread_bps=spread, cost_bps=spread + a.fees_bps,
                           coverage=gross / (spread + a.fees_bps), breakeven_fee_bps=gross - spread))
        for q in TAILS:
            gq, sq, nq = edge(yh, y, sp, 1 - q)
            tails.append(dict(horizon=hz, model=model, top_share=q, n=nq, gross_bps=gq, spread_bps=sq,
                              coverage=gq / (sq + a.fees_bps), breakeven_fee_bps=gq - sq))
        for (name,), n_g in g.group_by("name"):
            yh, y, sp = (n_g[c].to_numpy().astype(float) for c in ("yhat", "y", "spread"))
            gross, spread, n = edge(yh, y, sp, 0.9)
            sel = np.abs(yh) >= np.quantile(np.abs(yh), 0.9)
            r = np.sign(yh[sel]) * y[sel] * 1e4
            gross_t = float(r.mean() / (r.std(ddof=1) / np.sqrt(len(r)))) if len(r) > 2 else np.nan
            ic = float(spearmanr(yh, y).statistic) if np.ptp(yh) > 0 else np.nan
            names.append(dict(horizon=hz, model=model, name=name, rows=len(n_g), ic=ic, n_top=n,
                              gross_bps=gross, gross_t=gross_t, spread_bps=spread, coverage=gross / (spread + a.fees_bps),
                              breakeven_fee_bps=gross - spread))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(pooled).write_csv(out / "pooled.csv")
    pl.DataFrame(tails).write_csv(out / "tail_curve.csv")
    pl.DataFrame(names).sort("horizon", "model", "name").write_csv(out / "per_name.csv")
    with pl.Config(tbl_rows=80, tbl_cols=20, tbl_width_chars=200):
        print(pl.DataFrame(pooled))
        print(pl.DataFrame(tails).filter(pl.col("top_share") <= 0.05))


if __name__ == "__main__":
    main()
