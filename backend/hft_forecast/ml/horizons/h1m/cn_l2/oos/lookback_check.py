"""Longer lookbacks for the China L2 60 s model: a linear check before any GPU run.

Mr. Shi's feedback (Nov 27): the past-behaviour features are short against a 60 s horizon.
The notebook's longest windows are 5 min (flow, volatility) and 2 min (returns). This adds
day-level features that run out to half an hour or back to the open:

  ret_5m/15m/30m_bps     VWAP return over the last 5, 15, 30 min of trading time, or since
                         the open when the day is younger than that (no nulls at the open)
  ret_since_open_bps     VWAP return since the day's first price
  vol_15m/30m_bps        std of 5 s returns over 15 and 30 min (from 1 min of data on)
  flow_imbalance_15m/30m signed volume imbalance over 15 and 30 min
  flow_imbalance_open    signed volume imbalance since the open
  count_imbalance_30m    signed trade-count imbalance over 30 min
  range_pos_day          where the price sits in the day's running high-low range (0 to 1)
  dist_high/low_day_bps  distance below the running high and above the running low

These windows run over the whole day (the lunch break is skipped in trading time, as the
grid is contiguous), unlike the notebook's windows, which restart each session segment.
All are causal: they use bars up to and including t.

A least-squares model on clipped, standardized features is fit on January to April and
scored on May (validation) for the 27 notebook features alone and with the new ones.
June, the locked test month, is reported as a second month but chooses nothing.
Outputs in RESULTS_OUT (default `results/lookbacks`).
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from nbcode import before, src

BARS = Path(os.environ.get("BARS_DIR", "bars"))
RUN = Path(os.environ.get("RESULTS_DIR", "cn_l2_60s_research/results_60s_multihorizon"))
OUT = Path(os.environ.get("RESULTS_OUT", "results/lookbacks")); OUT.mkdir(parents=True, exist_ok=True)
MONTHS = [f"2025{m:02d}" for m in range(1, 7)]
TRAIN, EVAL = MONTHS[:4], ["202505", "202506"]

LONG_FEATURES = [
    "ret_5m_bps", "ret_15m_bps", "ret_30m_bps", "ret_since_open_bps",
    "vol_15m_bps", "vol_30m_bps",
    "flow_imbalance_15m", "flow_imbalance_30m", "flow_imbalance_open", "count_imbalance_30m",
    "range_pos_day", "dist_high_day_bps", "dist_low_day_bps",
]


def add_long_features(f, day_keys=("ticker", "date"), eps=1e-12):
    """Day-level lookbacks on the notebook's feature frame (needs px, ret_5s_bps, flow and price columns)."""
    day = list(day_keys)
    lp = pl.col("px").log()
    open_lp = lp.drop_nulls().first().over(day)
    signed = pl.col("buy_volume") - pl.col("sell_volume")
    total = pl.col("buy_volume") + pl.col("sell_volume")
    csig = (pl.col("buy_trades") - pl.col("sell_trades")).cast(pl.Float64)
    ctot = (pl.col("buy_trades") + pl.col("sell_trades")).cast(pl.Float64)
    rsum = lambda e, w: e.rolling_sum(w, min_samples=1).over(day)
    hi = pl.coalesce("high", "last_ff").cum_max().over(day)
    lo = pl.coalesce("low", "last_ff").cum_min().over(day)
    return f.with_columns(
        *[(1e4 * (lp - lp.shift(k).over(day).fill_null(open_lp))).alias(name)
          for k, name in ((60, "ret_5m_bps"), (180, "ret_15m_bps"), (360, "ret_30m_bps"))],
        (1e4 * (lp - open_lp)).alias("ret_since_open_bps"),
        pl.col("ret_5s_bps").rolling_std(180, min_samples=12).over(day).alias("vol_15m_bps"),
        pl.col("ret_5s_bps").rolling_std(360, min_samples=12).over(day).alias("vol_30m_bps"),
        (rsum(signed, 180) / (rsum(total, 180) + eps)).alias("flow_imbalance_15m"),
        (rsum(signed, 360) / (rsum(total, 360) + eps)).alias("flow_imbalance_30m"),
        (signed.cum_sum().over(day) / (total.cum_sum().over(day) + eps)).alias("flow_imbalance_open"),
        (rsum(csig, 360) / (rsum(ctot, 360) + eps)).alias("count_imbalance_30m"),
        ((pl.col("last_ff") - lo) / (hi - lo + eps)).alias("range_pos_day"),
        (1e4 * (hi / pl.col("last_ff") - 1)).alias("dist_high_day_bps"),
        (1e4 * (pl.col("last_ff") / lo - 1)).alias("dist_low_day_bps"),
    )


def main():
    g = {"__name__": "nb"}
    exec(src(4), g); exec(src(6), g)
    exec(before(src(8), "\n\nfor month in MONTHS"), g)
    exec(before(src(10), "grid = full_grid(bars)"), g)
    exec(before(src(12), "started = time.perf_counter()"), g)
    cfg = json.loads((RUN / "experiment_config.json").read_text())
    FEATURES, VOCAB = cfg["features"], cfg["stock_vocab"]
    BASE = [c for c in FEATURES if c != "volume_1m_stock_z"]
    read = lambda m: pl.read_parquet(BARS / f"bars_{m}.parquet").filter(pl.col("ticker").is_in(VOCAB))
    samples, vol_parts = {}, []
    for i, m in enumerate(MONTHS):
        bars = pl.concat([read(MONTHS[i - 1]), read(m)]) if i else read(m)
        f = g["add_features_labels"](g["full_grid"](bars), [g["PRIMARY_HORIZON_S"]], g["MAX_TRADE_AGE_SECONDS"])
        f = add_long_features(f).filter(pl.col("date").str.starts_with(m))
        if m in TRAIN:
            vol_parts.append(f.select("ticker", pl.col("log_volume_1m").cast(pl.Float64)))
        samples[m] = f.filter(pl.col("bucket") % 120 == 0).select(
            ["ticker", "date"] + BASE + LONG_FEATURES + ["target_60s_bps", "target_60s_valid"]).to_pandas()
        print(m, len(samples[m]), "sampled rows", flush=True)
    vol = (pl.concat(vol_parts).group_by("ticker").agg(pl.col("log_volume_1m").mean().alias("mu"),
                                                       pl.col("log_volume_1m").std().alias("sd"))
           .to_pandas().set_index("ticker"))
    ALL = FEATURES + LONG_FEATURES
    for d in samples.values():
        d["volume_1m_stock_z"] = (d.log_volume_1m - d.ticker.map(vol.mu)) / d.ticker.map(vol.sd).clip(lower=1e-6)
        d[ALL] = d[ALL].replace([np.inf, -np.inf], np.nan)

    r = lambda a, b: np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1]

    def ic(df, x):
        daily = np.array([r(s[x], s.target_60s_bps) for _, s in df.groupby("date") if len(s) >= 20])
        return r(df[x], df.target_60s_bps), daily.mean() / (daily.std(ddof=1) / np.sqrt(len(daily)))

    # Same rows for both sets: valid label and finite values for every feature in either set.
    keep = lambda d: d.target_60s_valid & np.isfinite(d.target_60s_bps) & np.isfinite(d[ALL]).all(axis=1)
    data = {m: samples[m].loc[keep(samples[m])] for m in MONTHS}
    tr = pd.concat([data[m] for m in TRAIN])

    def fit(feats):
        mu, sd = tr[feats].mean(), tr[feats].std().replace(0, 1)
        X = lambda df: np.column_stack([np.clip((df[feats] - mu) / sd, -5, 5), np.ones(len(df))])
        w = np.linalg.lstsq(X(tr), np.clip(tr.target_60s_bps, -100, 100), rcond=None)[0]
        return lambda df: X(df) @ w

    sets = {"notebook 27": FEATURES, "notebook 27 + long lookbacks": ALL}
    for name in LONG_FEATURES:
        sets[f"notebook 27 + {name}"] = FEATURES + [name]
    rows = []
    for name, feats in sets.items():
        model = fit(feats)
        for m in EVAL:
            a, t = ic(data[m].assign(p=model(data[m])), "p")
            rows.append({"features": name, "month": m, "rows": len(data[m]), "linear_ic": a, "linear_t": t})
    lin = pd.DataFrame(rows)
    # Paired test: per-session IC with and without the long lookbacks, same rows.
    base_m, full_m = fit(FEATURES), fit(ALL)
    paired = []
    for m in EVAL:
        d = data[m].assign(b=base_m(data[m]), f=full_m(data[m]))
        diff = np.array([r(s.f, s.target_60s_bps) - r(s.b, s.target_60s_bps)
                         for _, s in d.groupby("date") if len(s) >= 20])
        paired.append({"month": m, "sessions": len(diff), "mean_daily_ic_gain": diff.mean(),
                       "t": diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff))),
                       "sessions_better": (diff > 0).mean()})
    pd.DataFrame(paired).round(4).to_csv(OUT / "paired_gain.csv", index=False)
    print(pd.DataFrame(paired).round(4).to_string(index=False))
    uni = []
    for c in LONG_FEATURES + FEATURES:
        for m in EVAL:
            a, t = ic(data[m], c)
            uni.append({"feature": c, "new": c in LONG_FEATURES, "month": m, "ic": a, "t": t})
    lin.round(4).to_csv(OUT / "linear_ic.csv", index=False)
    pd.DataFrame(uni).round(4).to_csv(OUT / "single_feature_ic.csv", index=False)
    pd.set_option("display.width", 200)
    print(lin.pivot(index="features", columns="month", values="linear_ic").round(4).to_string())
    u = pd.DataFrame(uni)
    print(u[u.new].pivot(index="feature", columns="month", values="ic").round(4).to_string())


if __name__ == "__main__":
    main()
