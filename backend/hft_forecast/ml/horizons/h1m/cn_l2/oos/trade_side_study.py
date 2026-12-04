"""How much is lost when the aggressor side of a trade has to be inferred?

US TAQ does not say who initiated a trade, so the US features infer it (Lee and Ready
1991; Ellis, Michaely and O'Hara 2000; Jurkatis 2022). The China level 2 files do say:
Shanghai reports the aggressor in `bsflag`, and in Shenzhen it is the later of the two
order sequence numbers. That makes China a place to measure the cost of inference.

The quote rule, Lee and Ready and EMO need the prevailing quote, which these files do not
have, so only quote-free classifiers are tested:
  tick       trade-level tick rule: sign of the price change from the last different price
             (zero ticks take the previous sign), reset each day
  bar_tick   bar-level tick rule: all of a 5 s bar's volume signed by its VWAP against the
             previous bar's last price (the coarse version a 5 s bar dataset allows)
  bvc        bulk volume classification (Easley, Lopez de Prado and O'Hara 2012): a bar's
             buy share is Phi(r / sigma), r the bar's price change in bps and sigma the
             trailing 5 min std of 5 s changes, using only the past
  none       no order flow features at all

Stage `prep` (per month, raw ticks): trade-level tick rule accuracy against the true side,
and 5 s bars holding the tick-rule buy and sell volume and counts.
Stage `eval`: for each variant, the order flow features are rebuilt from that variant's
buy and sell volume with the notebook's own code, everything else unchanged, and a linear
model fit on January to April is scored on May (validation) and June (the locked test
month, used here only as a second month, not to choose anything).

Environment: RAW_DIR (l2tick_2025MM.csv.gz), BARS_DIR (the notebook's 5 s bars), WORK
(intermediate parquet), RESULTS_DIR (experiment_config.json of the first-half run),
RESULTS_OUT (default `results/trade_side`).
Usage: python trade_side_study.py prep 202501 [202502 ...]; python trade_side_study.py eval
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
from scipy.stats import norm

from nbcode import before, src

RAW = Path(os.environ.get("RAW_DIR", "raw"))
BARS = Path(os.environ.get("BARS_DIR", "bars"))
WORK = Path(os.environ.get("WORK", "trade_side_work")); WORK.mkdir(parents=True, exist_ok=True)
RUN = Path(os.environ.get("RESULTS_DIR", "cn_l2_60s_research/results_60s_multihorizon"))
OUT = Path(os.environ.get("RESULTS_OUT", "results/trade_side")); OUT.mkdir(parents=True, exist_ok=True)
MONTHS = [f"2025{m:02d}" for m in range(1, 7)]
TRAIN, EVAL = MONTHS[:4], ["202505", "202506"]
VARIANTS = ["true", "tick", "bar_tick", "bvc", "none"]

g = {"__name__": "nb"}
exec(src(4), g); exec(src(6), g)
exec(before(src(8), "\n\nfor month in MONTHS"), g)          # RAW_SCHEMA, sessions, trade_side()
exec(before(src(10), "grid = full_grid(bars)"), g)
exec(before(src(12), "started = time.perf_counter()"), g)
MORNING, AFTERNOON, GRID = g["MORNING"], g["AFTERNOON"], g["GRID_SECONDS"]
COLS = ["date", "sid", "exch", "time", "price", "qty", "bsflag", "bidseq", "offerseq", "seqno"]


def raw_to_parquet(month):
    """Stream one gzipped month into parquet with only the columns this study needs."""
    out = WORK / f"ticks_{month}.parquet"
    if out.exists():
        return out
    pa_types = {"date": "string", "sid": "string", "exch": "string", "time": "string",
                "price": "float64", "qty": "float64", "bsflag": "string",
                "bidseq": "int64", "offerseq": "int64", "seqno": "int64"}
    import pyarrow as pa
    reader = pacsv.open_csv(RAW / f"l2tick_{month}.csv.gz",
                            read_options=pacsv.ReadOptions(block_size=64 << 20),
                            convert_options=pacsv.ConvertOptions(
                                include_columns=COLS,
                                column_types={c: getattr(pa, t)() if t != "string" else pa.string()
                                              for c, t in pa_types.items()}))
    tmp = out.with_suffix(".tmp")
    writer = None
    for batch in reader:
        tbl = pa.Table.from_batches([batch])
        if writer is None:
            writer = pq.ParquetWriter(tmp, tbl.schema)
        writer.write_table(tbl)
    writer.close(); tmp.rename(out)
    return out


def prep(month):
    t0 = time.perf_counter()
    path = raw_to_parquet(month)
    hms = pl.col("time").str.split(":")
    secs = (hms.list.get(0).cast(pl.Float64) * 3600 + hms.list.get(1).cast(pl.Float64) * 60
            + hms.list.get(2).cast(pl.Float64))
    tr = (pl.scan_parquet(path)
          .with_columns(secs.alias("secs"), g["trade_side"]().alias("side"),
                        (pl.col("sid") + "." + pl.col("exch")).alias("ticker"))
          .filter((pl.col("price") > 0) & (pl.col("qty") > 0)
                  & (((pl.col("secs") >= MORNING[0]) & (pl.col("secs") < MORNING[1]))
                     | ((pl.col("secs") >= AFTERNOON[0]) & (pl.col("secs") < AFTERNOON[1]))))
          .select("ticker", "exch", "date", "secs", "seqno", "price", "qty", "side")
          .sort(["ticker", "date", "secs", "seqno"])
          .collect())
    # Tick rule: sign of the change from the last *different* price that day.
    d = pl.col("price") - pl.col("price").shift(1).over(["ticker", "date"])
    tr = tr.with_columns(pl.when(d > 0).then(1).when(d < 0).then(-1).otherwise(None).alias("_t")) \
           .with_columns(pl.col("_t").forward_fill().over(["ticker", "date"]).fill_null(0)
                         .cast(pl.Int8).alias("tick")).drop("_t")
    tr = tr.with_columns(((pl.col("secs") // GRID) * GRID + GRID).cast(pl.Int32).alias("bucket"),
                         ("q" + (1 + (5 * (pl.col("qty").rank("ordinal").over("ticker") - 1)
                                      / pl.len().over("ticker")).floor().cast(pl.Int32)).cast(pl.Utf8))
                           .alias("size_q"))
    signed = tr.filter(pl.col("side") != 0)
    hit = (pl.col("tick") == pl.col("side"))

    def acc(by):
        return (signed.group_by(by).agg(
            pl.len().alias("trades"),
            (pl.col("tick") == 0).mean().alias("unclassified_share"),
            hit.mean().alias("accuracy_trades"),
            (pl.col("qty") * hit).sum().truediv(pl.col("qty").sum()).alias("accuracy_volume"))
            .with_columns(pl.lit(month).alias("month")))

    acc(["exch"]).write_parquet(WORK / f"acc_exch_{month}.parquet")
    acc(["exch", "size_q"]).write_parquet(WORK / f"acc_size_{month}.parquet")
    acc(["ticker", "exch"]).write_parquet(WORK / f"acc_ticker_{month}.parquet")
    tb, ts = pl.col("tick") == 1, pl.col("tick") == -1
    bars = (tr.group_by(["ticker", "date", "bucket"])
            .agg(pl.col("qty").filter(tb).sum().alias("tick_buy_volume"),
                 pl.col("qty").filter(ts).sum().alias("tick_sell_volume"),
                 tb.sum().cast(pl.Int32).alias("tick_buy_trades"),
                 ts.sum().cast(pl.Int32).alias("tick_sell_trades"),
                 pl.col("qty").filter(pl.col("side") == 1).sum().alias("chk_buy_volume")))
    bars.write_parquet(WORK / f"tickbars_{month}.parquet")
    print(f"{month}: {tr.height:,} trades, {bars.height:,} bars, {time.perf_counter() - t0:.0f}s", flush=True)


def with_variant(grid, variant):
    """Replace the grid's buy and sell volume and counts with one classifier's version."""
    n = pl.col("n_trades").cast(pl.Float64)
    v = pl.col("volume")
    if variant == "true":
        return grid
    if variant == "tick":
        return grid.with_columns(pl.col("tick_buy_volume").alias("buy_volume"),
                                 pl.col("tick_sell_volume").alias("sell_volume"),
                                 pl.col("tick_buy_trades").alias("buy_trades"),
                                 pl.col("tick_sell_trades").alias("sell_trades"))
    if variant == "none":
        return grid.with_columns(pl.lit(0.0).alias("buy_volume"), pl.lit(0.0).alias("sell_volume"),
                                 pl.lit(0).alias("buy_trades"), pl.lit(0).alias("sell_trades"))
    seg = g["SEG_KEYS"]
    prev_last = pl.col("last").forward_fill().over(g["DAY_KEYS"]).shift(1).over(g["DAY_KEYS"])
    if variant == "bar_tick":
        vwap = pl.col("amount") / pl.col("volume")
        s = (pl.when(vwap > prev_last + 1e-9).then(1.0).when(vwap < prev_last - 1e-9).then(-1.0)
             .otherwise(None))
        grid = grid.with_columns(pl.when(pl.col("volume") > 0).then(s).otherwise(None).alias("_s")) \
                   .with_columns(pl.col("_s").forward_fill().over(g["DAY_KEYS"]).fill_null(0.0).alias("_s"))
        share = (pl.col("_s") + 1) / 2
    else:   # bvc
        lp = pl.col("last").forward_fill().over(g["DAY_KEYS"]).log()
        grid = grid.with_columns((1e4 * (lp - lp.shift(1).over(g["DAY_KEYS"]))).fill_null(0.0).alias("_r"))
        grid = grid.with_columns(pl.col("_r").shift(1).rolling_std(60, min_samples=12).over(seg).alias("_sd"))
        z = (pl.col("_r") / pl.col("_sd")).fill_nan(0.0).fill_null(0.0).clip(-8, 8)
        grid = grid.with_columns(pl.Series("_phi", norm.cdf(grid.select(z).to_series().to_numpy())))
        share = pl.col("_phi")
    return grid.with_columns((v * share).alias("buy_volume"), (v * (1 - share)).alias("sell_volume"),
                             (n * share).alias("buy_trades"), (n * (1 - share)).alias("sell_trades")) \
               .drop(["_s", "_r", "_sd", "_phi"], strict=False)


def bar_accuracy(grid, variant):
    """Volume-weighted bar accuracy: the share of volume put on the right side."""
    v = with_variant(grid, variant)
    tb, ts = grid["buy_volume"].to_numpy(), grid["sell_volume"].to_numpy()
    vb, vs = v["buy_volume"].to_numpy(), v["sell_volume"].to_numpy()
    tot = (tb + ts)
    right = np.minimum(tb, vb) + np.minimum(ts, vs)
    m = tot > 0
    imb_t = (tb - ts)[m] / tot[m]
    imb_v = (vb - vs)[m] / np.maximum(vb + vs, 1e-12)[m]
    return right[m].sum() / tot[m].sum(), np.corrcoef(imb_t, imb_v)[0, 1]


def eval_all():
    cfg = json.loads((RUN / "experiment_config.json").read_text())
    FEATURES, VOCAB = cfg["features"], cfg["stock_vocab"]
    FLOW = g["FLOW_FEATURES"]
    K = g["PRIMARY_HORIZON_S"] // GRID
    read = lambda m: (pl.read_parquet(BARS / f"bars_{m}.parquet").filter(pl.col("ticker").is_in(VOCAB))
                      .join(pl.read_parquet(WORK / f"tickbars_{m}.parquet"), on=["ticker", "date", "bucket"], how="left"))
    samples = {v: {} for v in VARIANTS}
    vol_parts, bar_acc = [], []
    for i, m in enumerate(MONTHS):
        bars = pl.concat([read(MONTHS[i - 1]), read(m)]) if i else read(m)
        chk = bars.filter((pl.col("buy_volume") - pl.col("chk_buy_volume").fill_null(0)).abs() > 1e-6).height
        assert chk == 0, f"{m}: {chk} bars where the raw true side does not match the cached bars"
        grid = g["full_grid"](bars)
        for c in ("tick_buy_volume", "tick_sell_volume", "tick_buy_trades", "tick_sell_trades"):
            grid = grid.with_columns(pl.col(c).fill_null(0))
        this = grid.filter(pl.col("date").str.starts_with(m))
        for v in ("tick", "bar_tick", "bvc"):
            a, r = bar_accuracy(this, v)
            bar_acc.append({"month": m, "variant": v, "volume_accuracy": a, "imbalance_corr_with_true": r})
        for v in VARIANTS:
            f = g["add_features_labels"](with_variant(grid, v), [g["PRIMARY_HORIZON_S"]], g["MAX_TRADE_AGE_SECONDS"])
            f = f.filter(pl.col("date").str.starts_with(m))
            if v == "true" and m in TRAIN:
                vol_parts.append(f.select("ticker", pl.col("log_volume_1m").cast(pl.Float64)))
            base = [c for c in FEATURES if c != "volume_1m_stock_z"]
            samples[v][m] = f.filter(pl.col("bucket") % 120 == 0).select(
                ["ticker", "date"] + base + ["target_60s_bps", "target_60s_valid"]).to_pandas()
        print(m, "features built", flush=True)
    vol = (pl.concat(vol_parts).group_by("ticker").agg(pl.col("log_volume_1m").mean().alias("mu"),
                                                       pl.col("log_volume_1m").std().alias("sd"))
           .to_pandas().set_index("ticker"))
    for v in VARIANTS:
        for d in samples[v].values():
            d["volume_1m_stock_z"] = (d.log_volume_1m - d.ticker.map(vol.mu)) / d.ticker.map(vol.sd).clip(lower=1e-6)
            d[FEATURES] = d[FEATURES].replace([np.inf, -np.inf], np.nan)

    r = lambda a, b: np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1]

    def ic(df, x):
        daily = np.array([r(s[x], s.target_60s_bps) for _, s in df.groupby("date") if len(s) >= 20])
        return r(df[x], df.target_60s_bps), daily.mean() / (daily.std(ddof=1) / np.sqrt(len(daily)))

    # Same rows for every variant: a row is kept only if it is valid under the true side.
    def keep(d):
        return d.target_60s_valid & np.isfinite(d.target_60s_bps) & np.isfinite(d[FEATURES]).all(axis=1)
    masks = {m: keep(samples["true"][m]) for m in MONTHS}
    lin, uni = [], []
    for v in VARIANTS:
        feats = [c for c in FEATURES if not (v == "none" and c in FLOW)]
        tr = pd.concat([samples[v][m].loc[masks[m]] for m in TRAIN])
        mu, sd = tr[feats].mean(), tr[feats].std().replace(0, 1)
        X = lambda df: np.column_stack([np.clip(((df[feats] - mu) / sd).fillna(0), -5, 5), np.ones(len(df))])
        w = np.linalg.lstsq(X(tr), np.clip(tr.target_60s_bps, -100, 100), rcond=None)[0]
        for m in EVAL:
            d = samples[v][m].loc[masks[m]]
            d = d.assign(linear=X(d) @ w)
            a, t = ic(d, "linear")
            lin.append({"variant": v, "month": m, "rows": len(d), "linear_ic": a, "linear_t": t})
            if v != "none":
                for c in FLOW:
                    a, t = ic(d.assign(x=d[c].fillna(0)), "x")
                    uni.append({"variant": v, "month": m, "feature": c, "ic": a, "t": t})
    lin = pd.DataFrame(lin)
    true_ic = lin[lin.variant == "true"].set_index("month").linear_ic
    none_ic = lin[lin.variant == "none"].set_index("month").linear_ic
    lin["flow_contribution_kept"] = [(row.linear_ic - none_ic[row.month]) / (true_ic[row.month] - none_ic[row.month])
                                     for row in lin.itertuples()]
    lin.round(4).to_csv(OUT / "linear_ic_by_variant.csv", index=False)
    pd.DataFrame(uni).round(4).to_csv(OUT / "flow_feature_ic_by_variant.csv", index=False)
    pd.DataFrame(bar_acc).round(4).to_csv(OUT / "bar_accuracy.csv", index=False)

    for name in ("exch", "size", "ticker"):
        parts = [pl.read_parquet(WORK / f"acc_{name}_{m}.parquet") for m in MONTHS]
        pl.concat(parts).sort(["month"]).to_pandas().round(4).to_csv(OUT / f"tick_rule_accuracy_by_{name}.csv", index=False)
    pd.set_option("display.width", 200)
    print(lin.round(4).to_string(index=False))
    print(pd.DataFrame(bar_acc).groupby("variant")[["volume_accuracy", "imbalance_corr_with_true"]].mean().round(3))


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        for m in sys.argv[2:] or MONTHS:
            prep(m)
    else:
        eval_all()
