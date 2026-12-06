"""The extra inputs of Rushil's V10 notebook (Mr. Shi's three points), on the 1 min lane's data.

WRDS_TAQ_L1_V10_Employer_Features_60s_Run_All.ipynb tests longer quote summaries and trade-level
flow on 12 stocks; its trade part never ran (the WRDS query timed out). This builds the same
inputs from the 50-name 2024 bars this lane already has (quote bars, trade bars and the
per-trade signed bars of `pull-taq --signed`), keeping only the ones the h1m feature sets do
not already have:

Quote summaries over 5, 15 and 30 min (60, 180, 360 bars), OFI depth-normalized as in `ofi`:
  f_v10_logret_180, f_v10_vol_180             15 min return and 5 s return std (5 and 30 min are in A)
  f_v10_ofi_asinh_mean_{w}                   asinh of the mean normalized OFI
  f_v10_ofi_consistency_{w}                  sum(OFI) / sum(|OFI|)
  f_v10_ofi_gross_log_{w}                    log1p(sum(|OFI|))
  f_v10_spread_mean_180, f_v10_imbalance_mean_180   (5 and 30 min are in A)

Trade flow over 1, 5 and 15 min (12, 60, 180 bars), Lee-Ready signs per trade:
  f_v10_tr_vol_imb_{w}       (buy - sell) / classified volume
  f_v10_tr_cnt_imb_{w}       (buy - sell) / classified trade count
  f_v10_tr_buy_int_{w}, f_v10_tr_sell_int_{w}   buy and sell trades per second
  f_v10_tr_log_vol_int_{w}   log1p(shares per second)
  f_v10_tr_vwap_dev_{w}      10,000 (VWAP / mid - 1)
  f_v10_tr_classified_{w}    classified / all volume
  f_v10_tr_no_trades_{w}, f_v10_tr_no_classified_{w}   indicators
  f_v10_tr_lr_emo_dis_{w}    |LR buy volume - EMO buy volume| / volume, a volume-based lower
                             bound on the notebook's count of trades the two rules sign apart

Left out: the notebook's dollar imbalance (the signed bars carry volume, not dollars; within a
5 s bar it is the volume imbalance), its open-proxy delay and window-coverage inputs (these
names quote from 09:30 and the test rows start at 10:00, so they are constant), and its from-
open return and session range (already in A as f_logret_since_open_bps, f_range_*).

Undefined ratios (no trades in the window) are 0, with the indicators carrying the gap.
Writes one parquet per stock with the keys and the f_v10_ columns, on exactly the rows of
FEAT_DIR (the build.py output), so evaluate.py can join them.

Usage (from the repo root): python v10_features.py FEAT_DIR OUT_DIR [N_PROCS]
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import polars as pl

from hft_forecast.core import columns as C
from hft_forecast.core.calendar import TradingCalendar
from hft_forecast.data.manifest import Manifest
from hft_forecast.ml.base import SESSION_ID
from hft_forecast.ml.datasets import load_bars, with_session_columns
from hft_forecast.ml.features.ofi import add_order_flow

MANIFEST = Manifest.load(Path("data/manifests"), "sp_2024_5s")
EPS = 1e-12
BPS = 1e4
QUOTE_WINDOWS = (60, 180, 360)
TRADE_WINDOWS = (12, 60, 180)
BAR_SECONDS = 5


def v10(f: pl.DataFrame) -> pl.DataFrame:
    g = [C.INSTRUMENT, SESSION_ID]
    rs = lambda e, w: e.rolling_sum(w, min_samples=1).over(g)
    rm = lambda e, w: e.rolling_mean(w, min_samples=1).over(g)
    f = add_order_flow(f).with_columns(
        (pl.col("ofi").fill_null(0.0) / (rm(pl.col("depth"), 60) + EPS)).alias("_ofi"),
        pl.col(C.MID).log().alias("_lm"),
        ((pl.col(C.BID_SIZE) - pl.col(C.ASK_SIZE)) / (pl.col(C.BID_SIZE) + pl.col(C.ASK_SIZE) + EPS)).alias("_imb"),
    ).with_columns((pl.col("_lm") - pl.col("_lm").shift(1).over(g)).fill_null(0.0).alias("_r1"))
    ofi, aofi = pl.col("_ofi"), pl.col("_ofi").abs()
    out = [
        ((pl.col("_lm") - pl.col("_lm").shift(180).over(g)) * BPS).alias("f_v10_logret_180"),
        (pl.col("_r1").rolling_std(180).over(g) * BPS).alias("f_v10_vol_180"),
        rm(pl.col(C.SPREAD_BPS), 180).alias("f_v10_spread_mean_180"),
        rm(pl.col("_imb"), 180).alias("f_v10_imbalance_mean_180"),
    ]
    for w in QUOTE_WINDOWS:
        out += [
            rm(ofi, w).arcsinh().alias(f"f_v10_ofi_asinh_mean_{w}"),
            (rs(ofi, w) / (rs(aofi, w) + 1e-8)).alias(f"f_v10_ofi_consistency_{w}"),
            rs(aofi, w).log1p().alias(f"f_v10_ofi_gross_log_{w}"),
        ]
    buy, sell = pl.col("lr_buy_volume"), pl.col("lr_sell_volume")
    bt, st = pl.col("lr_buy_trades"), pl.col("lr_sell_trades")
    vol = pl.col(C.VOLUME)
    dollars = pl.col(C.VWAP).fill_null(0.0) * vol
    dis = (pl.col("lr_buy_volume") - pl.col("emo_buy_volume")).abs()
    ratio = lambda num, den: pl.when(den > 0).then(num / (den + EPS)).otherwise(0.0)
    for w in TRADE_WINDOWS:
        secs = w * BAR_SECONDS
        cv, ac = rs(buy + sell, w), rs(vol, w)
        out += [
            ratio(rs(buy - sell, w), cv).alias(f"f_v10_tr_vol_imb_{w}"),
            ratio(rs(bt - st, w), rs(bt + st, w)).alias(f"f_v10_tr_cnt_imb_{w}"),
            (rs(bt, w) / secs).alias(f"f_v10_tr_buy_int_{w}"),
            (rs(st, w) / secs).alias(f"f_v10_tr_sell_int_{w}"),
            (ac / secs).log1p().alias(f"f_v10_tr_log_vol_int_{w}"),
            pl.when(ac > 0).then((rs(dollars, w) / (ac + EPS) / pl.col(C.MID) - 1) * BPS)
            .otherwise(0.0).alias(f"f_v10_tr_vwap_dev_{w}"),
            ratio(cv, ac).alias(f"f_v10_tr_classified_{w}"),
            (ac == 0).cast(pl.Float64).alias(f"f_v10_tr_no_trades_{w}"),
            (cv == 0).cast(pl.Float64).alias(f"f_v10_tr_no_classified_{w}"),
            ratio(rs(dis, w), ac).alias(f"f_v10_tr_lr_emo_dis_{w}"),
        ]
    return f.with_columns(out)


def build(sym: str, feat: Path, out: Path) -> str:
    path = out / f"{sym}.parquet"
    if path.exists():
        return f"{sym} cached"
    q = load_bars(MANIFEST, sym).collect()
    t = load_bars(MANIFEST, sym, "taq_trade_bars").select(C.TIMESTAMP, C.VOLUME, C.VWAP).collect()
    s = load_bars(MANIFEST, sym, "taq_signed_trade_bars").select(
        C.TIMESTAMP, "lr_buy_volume", "lr_sell_volume", "lr_buy_trades", "lr_sell_trades",
        "emo_buy_volume").collect()
    f = q.join(t, on=C.TIMESTAMP, how="left").join(s, on=C.TIMESTAMP, how="left")
    f = f.with_columns(pl.col(c).fill_null(0.0) for c in
                       [C.VOLUME, "lr_buy_volume", "lr_sell_volume", "lr_buy_trades", "lr_sell_trades",
                        "emo_buy_volume"])
    f = v10(with_session_columns(f, TradingCalendar()))
    cols = [c for c in f.columns if c.startswith("f_v10_")]
    keys = pl.read_parquet(feat / f"{sym}.parquet", columns=[C.INSTRUMENT, C.TIMESTAMP])
    f = keys.join(f.select(C.TIMESTAMP, *[pl.col(c).cast(pl.Float32) for c in cols]),
                  on=C.TIMESTAMP, how="left")
    assert len(f) == len(keys)
    f.write_parquet(path)
    return f"{sym} {len(f)} rows, {len(cols)} features"


if __name__ == "__main__":
    feat, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    procs = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    syms = sorted(p.stem for p in feat.glob("*.parquet"))
    with Pool(procs) as pool:
        for msg in pool.starmap(build, [(s, feat, out) for s in syms]):
            print(msg, flush=True)
