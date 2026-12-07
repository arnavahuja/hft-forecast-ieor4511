"""Shared pieces for running Rushil's Execution Lab (visualizer/ on the rushil branch) at all three horizons.

The Execution Lab engine is used unchanged. Its Config only accepts a 60 s horizon, so HorizonConfig
below is a subclass that also accepts 30 s and 300 s and decides once per horizon (non-overlapping
trades, like the shared metrics). Every other setting and check is Rushil's.
"""
import dataclasses
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd
import polars as pl

HORIZONS = {"30s": 30, "1min": 60, "5min": 300}
# every model each group trained, main ones first, plus the last-return baseline (the zero baseline never trades)
MODELS = {"30s": {"ridge_D": "ridge_D", "lightgbm": "LightGBM", "elastic_net": "elastic net", "tcn": "TCN",
                  "obi_ridge": "OBI ridge", "last_sign": "last-return baseline"},
          "1min": {"logit_ridge@1.0.0": "logit ridge", "torch_seq@1.0.0": "GRU",
                   "last_sign@1.0.0": "last-return baseline"},
          "5min": {"h5m_gru@1.0.0": "GRU", "lgbm@1.0.0": "LightGBM", "logit_ridge@1.0.0": "logit ridge",
                   "h5m_mlp@1.0.0": "MLP", "last_sign@1.0.0": "last-return baseline"}}
MAIN = {"30s": ["ridge_D", "lightgbm"], "1min": ["logit_ridge@1.0.0", "torch_seq@1.0.0"],
        "5min": ["h5m_gru@1.0.0", "lgbm@1.0.0"]}  # the two per horizon on the deck slides


def folder(horizon, model, setting):
    return f"{horizon}_{MODELS[horizon][model].replace(' ', '_')}_{setting}"
SETTINGS = {"default": {},  # Execution Lab defaults: $0.003 a share, 0.5 bps edge buffer
            "no_fees": {"fee_per_share": 0.0, "threshold_bps": 0.0}}
# Latency sweep (replay_all.py --sweep): both cost settings at 0 ms, the Lab's 10 ms, 5 s and 10 s.
LATENCIES_MS = (0, 10, 5000, 10000)
SWEEP = {f"{name}_lat{ms}": {**cfg, "latency_ms": ms} for name, cfg in SETTINGS.items() for ms in LATENCIES_MS}


def use_lab(path):
    path = str(Path(path).resolve())
    if path not in sys.path:
        sys.path.insert(0, path)


@lru_cache(None)
def _config_class():
    from hft.engine import Config

    @dataclasses.dataclass(frozen=True)
    class HorizonConfig(Config):
        def __post_init__(self):
            if self.horizon_s not in (30, 60, 300):
                raise ValueError("horizon_s must be 30, 60 or 300")
            if not 0 <= self.decision_phase_s < self.decision_s:
                raise ValueError("Invalid decision phase")
            # every other check is Rushil's, run on the same settings at his fixed 60 s horizon
            Config(**{**dataclasses.asdict(self), "horizon_s": 60, "decision_s": 60, "decision_phase_s": 0})

    return HorizonConfig


def horizon_config(horizon_s=60, **overrides):
    overrides.setdefault("decision_s", horizon_s)
    # a saved-forecast tape only reads the latest quote, so keep the engine's minimum history (60 rows,
    # default 240): same trades, much faster
    overrides.setdefault("history_rows", 60)
    return _config_class()(horizon_s=horizon_s, **overrides)


def _utc(col):
    return pl.col(col).dt.cast_time_unit("us").dt.convert_time_zone("UTC")


def build_tapes(h30s, h1m, h5m, out):
    """Forecasts in bps at each horizon's decision times, one parquet per horizon in out/."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d = (pl.scan_parquet(h30s).filter(pl.col("model").is_in(list(MODELS["30s"])))
         .filter((pl.col("t_ns") - pl.col("session_start_ns")) % (30 * 10**9) == 0)
         .select((pl.col("date").str.to_datetime("%Y-%m-%d", time_unit="us")
                  + pl.duration(nanoseconds=pl.col("t_ns"))).dt.replace_time_zone("America/New_York")
                 .dt.convert_time_zone("UTC").alias("timestamp"),
                 pl.col("ticker").alias("symbol"), "model", (pl.col("score") * 1e4).alias("prediction_bps")))
    tapes = {"30s": d}
    tapes["1min"] = pl.concat([
        pl.scan_parquet(p).filter(pl.col("model").is_in(list(MODELS["1min"])))
        .select(_utc("timestamp"), pl.col("instrument_id").alias("symbol"), "model",
                (pl.col("y_hat_logret") * 1e4).alias("prediction_bps"))
        .filter(pl.col("timestamp").dt.second() == 0) for p in h1m])
    tapes["5min"] = pl.concat([
        pl.scan_parquet(str(Path(r) / "predictions.parquet")).filter(pl.col("model").is_in(list(MODELS["5min"])))
        .filter(pl.col("seconds_since_open").cast(pl.Int64) % 300 == 0)
        .select(_utc("timestamp"), pl.col("instrument_id").alias("symbol"), "model",
                (pl.col("y_hat_logret") * 1e4).alias("prediction_bps")) for r in h5m])
    for hz, t in tapes.items():
        t = (t.filter(pl.col("prediction_bps").is_finite())
             .unique(["model", "symbol", "timestamp"], keep="first")
             .with_columns(pl.col("timestamp").dt.convert_time_zone("America/New_York").dt.date()
                           .cast(pl.Utf8).alias("day"))
             .sort("model", "day", "timestamp", "symbol").collect())
        t.write_parquet(out / f"{hz}.parquet")
        print(hz, t.height, "forecasts,", t["day"].n_unique(), "days", flush=True)


def common_days(tapes_dir, start="2024-05-01", end="2024-12-31"):
    days = None
    for hz in HORIZONS:
        d = set(pl.scan_parquet(Path(tapes_dir) / f"{hz}.parquet").select(pl.col("day").unique())
                .collect()["day"].to_list())
        days = d if days is None else days & d
    return sorted(x for x in days if start <= x <= end)


def tape_rows(tapes_dir, horizon, model, day):
    t = (pl.scan_parquet(Path(tapes_dir) / f"{horizon}.parquet")
         .filter((pl.col("model") == model) & (pl.col("day") == day))
         .with_columns(pl.col("timestamp").dt.strftime("%Y-%m-%dT%H:%M:%S%:z").alias("ts")).collect())
    return pd.DataFrame({"timestamp": t["ts"], "symbol": t["symbol"], "prediction_bps": t["prediction_bps"],
                         "available_at": t["ts"]})


def forecast_tape(rows, tmp_path, name):
    """Rushil's ForecastTape, loaded from a CSV like any saved forecast tape."""
    from hft.models import ForecastTape
    rows.to_csv(tmp_path, index=False)
    try:
        tape = ForecastTape(str(tmp_path))
    finally:
        Path(tmp_path).unlink(missing_ok=True)
    tape.name = name
    return tape


def quotes(bars_dir, day):
    """One day of 5 s NBBO bars for all names, in the Execution Lab's quote format (sizes in shares).

    bars_dir is either the per-name 5 s bar files, or a folder of per-day files written by split_quotes
    (DAY.parquet, already in this format), which is what the hosted dashboard reads."""
    from hft.data import normalize
    one = Path(bars_dir) / f"{day}.parquet"
    if one.exists():
        return normalize(pd.read_parquet(one))
    return normalize(_quotes_frame(bars_dir, day).to_pandas())


def split_quotes(bars_dir, days, out):
    """Write one quote file per day (all names) so the dashboard can load a day in one read."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for day in days:
        _quotes_frame(bars_dir, day).sort("timestamp", "symbol").write_parquet(out / f"{day}.parquet")


def _quotes_frame(bars_dir, day):
    lo = pd.Timestamp(f"{day} 09:30", tz="America/New_York").tz_convert("UTC")
    hi = pd.Timestamp(f"{day} 16:00", tz="America/New_York").tz_convert("UTC")
    q = (pl.scan_parquet(str(Path(bars_dir) / "*.parquet"))
         .filter(pl.col("timestamp").is_between(lo, hi))
         .select("timestamp", pl.col("instrument_id").alias("symbol"), "bid", "ask",
                 (pl.col("bid_size") * 100).alias("bid_size"), (pl.col("ask_size") * 100).alias("ask_size"))
         .filter(pl.all_horizontal(pl.col("bid", "ask", "bid_size", "ask_size").is_finite())
                 & (pl.col("bid") > 0) & (pl.col("ask") >= pl.col("bid"))
                 & (pl.col("bid_size") >= 0) & (pl.col("ask_size") >= 0))
         .unique(["timestamp", "symbol"], keep="first")
         .collect())
    return q
