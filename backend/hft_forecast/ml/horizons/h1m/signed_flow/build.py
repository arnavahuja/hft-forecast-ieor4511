"""Per-stock features for the signed-flow comparison, built with the h1m pipeline as it stands.

For each instrument: the quote bars of sp_2024_5s, the trade bars and the signed trade bars
joined on, session columns, every feature set in h1m/config.yaml (Arnav's, including his
bar-level trade_flow), then trade-level versions of the same trade_flow columns from the
signed bars, then the h1m labels (60 s forward log return on mid_twap). Rows are sampled
every 30 s of the session to keep the evaluation in memory.

Usage (from the repo root): python build.py OUT_DIR [N_PROCS] [--split]

--split also joins the flow split bars (venue, size, retail) and adds the flow_split set.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import polars as pl

from hft_forecast.core import columns as C
from hft_forecast.core.calendar import TradingCalendar
from hft_forecast.data.manifest import Manifest
from hft_forecast.ml.base import FWD_LOGRET, LABEL_VALID, SECONDS_SINCE_OPEN, SESSION_ID
from hft_forecast.ml.config import ExperimentConfig
from hft_forecast.ml.datasets import _labelled, load_bars, with_session_columns
from hft_forecast.ml.features.registry import FEATURE_SETS, feature_columns

CONFIG = ExperimentConfig.load(Path("backend/hft_forecast/ml/horizons/h1m/config.yaml"))
MANIFEST = Manifest.load(Path("data/manifests"), "sp_2024_5s")
METHODS = ("lr", "emo", "tick", "quote")
EPS = 1e-12
SAMPLE_SECONDS = 30


def trade_level_features(f: pl.DataFrame) -> pl.DataFrame:
    """The trade_flow columns rebuilt from each print's own sign instead of the bar's vwap."""
    g = [C.INSTRUMENT, SESSION_ID]
    vol = pl.col(C.VOLUME)
    rs = lambda e, w: e.rolling_sum(w, min_samples=1).over(g)
    out = []
    for m in METHODS:
        signed = pl.col(f"{m}_buy_volume") - pl.col(f"{m}_sell_volume")
        out += [
            pl.when(vol > 0).then(signed / (vol + EPS)).otherwise(0.0).alias(f"f_tl_sign_{m}"),
            (rs(signed, 12) / (rs(vol, 12) + EPS)).alias(f"f_tl_imb_{m}_12"),
            (signed.cum_sum().over(g) / (vol.cum_sum().over(g) + EPS)).alias(f"f_tl_imb_{m}_open"),
        ]
    lr = pl.col("lr_buy_volume") - pl.col("lr_sell_volume")
    cnt = pl.col("lr_buy_trades") - pl.col("lr_sell_trades")
    out += [
        (rs(lr, 60) / (rs(vol, 60) + EPS)).alias("f_tl_imb_lr_60"),
        (rs(lr, 360) / (rs(vol, 360) + EPS)).alias("f_tl_imb_lr_360"),
        (rs(cnt, 12) / (rs(pl.col("lr_buy_trades") + pl.col("lr_sell_trades"), 12) + EPS)).alias(
            "f_tl_count_imb_lr_12"),
    ]
    return f.with_columns(out)


def build(sym: str, out: Path, split: bool = False) -> str:
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{sym}.parquet"
    if path.exists():
        return f"{sym} cached"
    q = load_bars(MANIFEST, sym).collect()
    t = load_bars(MANIFEST, sym, "taq_trade_bars").select(C.TIMESTAMP, C.VOLUME, C.N_TRADES, C.VWAP).collect()
    s = load_bars(MANIFEST, sym, "taq_signed_trade_bars").drop(C.INSTRUMENT, C.VOLUME, C.N_TRADES).collect()
    if split:
        x = load_bars(MANIFEST, sym, "taq_flow_split_bars").drop(C.INSTRUMENT, C.VOLUME, C.N_TRADES).collect()
        assert len(x) == len(s)
        s = s.join(x, on=C.TIMESTAMP, how="left")
    f = q.join(t, on=C.TIMESTAMP, how="left").join(s, on=C.TIMESTAMP, how="left")
    sig_cols = [c for c in s.columns if c != C.TIMESTAMP]
    f = f.with_columns(pl.col(C.VOLUME).fill_null(0.0), pl.col(C.N_TRADES).fill_null(0.0),
                       *[pl.col(c).fill_null(0.0) for c in sig_cols])
    # every trade bar has a signed row, or the comparison is off (a handful of trade bars per
    # year fall in a quote gap and leave the quote grid; they leave both feature sets alike)
    assert len(s) == len(t)
    f = with_session_columns(f, TradingCalendar())
    for ref in CONFIG.features:
        f = FEATURE_SETS.get(ref.name).create(ref.params).compute(f)
    f = trade_level_features(f)
    if split:
        f = FEATURE_SETS.get("flow_split").create({}).compute(f)
    f = _labelled(f, CONFIG)
    keep = (pl.col(LABEL_VALID) & ((pl.col(SECONDS_SINCE_OPEN) % SAMPLE_SECONDS) == 0))
    f = f.filter(keep).select(
        C.INSTRUMENT, C.TIMESTAMP,
        pl.col(C.TIMESTAMP).dt.convert_time_zone("America/New_York").dt.date().alias("date"),
        FWD_LOGRET, *[pl.col(c).cast(pl.Float32) for c in feature_columns(f)])
    f.write_parquet(path)
    return f"{sym} {len(f)} rows, {len(feature_columns(f))} features"


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--split"]
    split = "--split" in sys.argv
    out = Path(args[0]); out.mkdir(parents=True, exist_ok=True)
    procs = int(args[1]) if len(args) > 1 else 4
    syms = [l.strip() for l in open("symbols.txt") if l.strip()]
    with Pool(procs) as pool:
        for msg in pool.starmap(build, [(s, out, split) for s in syms]):
            print(msg, flush=True)
